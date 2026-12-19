"""Render EER files into a numpy array."""

import gc
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import floor

import numpy as np
import torch

from eerfile import backend as _backend
from eerfile.data_models import EERHeader
from eerfile.read_eer import read_frames


def frames_per_output_frame(
    header: EERHeader, dose_per_output_frame: float, total_fluence: float | None
) -> tuple[int, int]:
    """(EER frames per output frame, number of output frames), as :func:`render`."""
    if total_fluence is None:
        dose_per_eer_frame = header.dose_per_frame_electrons_per_square_angstrom
    else:
        dose_per_eer_frame = total_fluence / header.n_frames
    eer_frames_per_output_frame = round(dose_per_output_frame / dose_per_eer_frame)
    n_output_frames = floor(header.n_frames / eer_frames_per_output_frame)
    return eer_frames_per_output_frame, n_output_frames


def render(
    file: os.PathLike,
    dose_per_output_frame: float,
    total_fluence: float | None = None,
    chunk_size: int | None = None,
    max_workers: int | None = None,
    *,
    super_resolution: int = 1,
    backend: str | None = None,
) -> np.ndarray:
    """
    Render EER files into a numpy array.

    Parameters
    ----------
    file: os.PathLike
        File containing image data in EER format.
    dose_per_output_frame: float
        Dose per output frame in rendered image in electrons per square angstrom.
    total_fluence: Optional[float]
        Total fluence in electrons per square angstrom.
        If not specified, the fluence from the EER file header will be used.
    chunk_size: Optional[int]
        Number of output frames to process in each chunk. If None, processes
        all frames at once (original behavior). Specify to reduce memory usage.
    max_workers: Optional[int]
        Maximum number of worker threads.
        If None, uses default ThreadPoolExecutor behavior (the reference
        backend) or ``torch.get_num_threads()`` (the Mojo backend).
    super_resolution: int
        1 (default) renders on the sensor pixels; 2 or 4 also use the sub-pixel
        position of each event, for a 2x or 4x larger image along each axis.
    backend: str
        ``"auto"``, ``"mojo"`` or ``"reference"`` (see :mod:`eerfile.backend`).

    Returns
    -------
    image: np.ndarray
        `(b, h, w)` rendered image.

    """
    if _backend.resolve(backend) == "reference":
        return _render_reference(
            file,
            dose_per_output_frame,
            total_fluence,
            chunk_size,
            max_workers,
            super_resolution,
        )
    from ._render import (
        open_layout,
        render_groups_from_layout,
        super_resolution_factors,
    )

    layout = open_layout(file, backend, whole=True)
    header = EERHeader.from_metadata(layout.metadata())
    k, n_output_frames = frames_per_output_frame(
        header, dose_per_output_frame, total_fluence
    )
    hs, vs = super_resolution_factors(layout, super_resolution)
    h, w = layout.height * vs, layout.width * hs
    image = np.empty(shape=(n_output_frames, h, w), dtype=np.uint16)
    if chunk_size is None:
        chunk_size = max(n_output_frames, 1)
    n_eer = min(header.n_frames, layout.n_frames)
    for chunk_start in range(0, n_output_frames, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_output_frames)
        bounds = np.minimum(np.arange(chunk_start, chunk_end + 1) * k, n_eer)
        frames = np.arange(bounds[0], bounds[-1], dtype=np.int64)
        render_groups_from_layout(
            layout,
            frames,
            (bounds - bounds[0]).astype(np.int64),
            factor=super_resolution,
            dtype=torch.uint16,
            backend=backend,
            threads=max_workers,
            out=torch.from_numpy(image[chunk_start:chunk_end]),
        )
    return image


def _render_reference(
    file: os.PathLike,
    dose_per_output_frame: float,
    total_fluence: float | None = None,
    chunk_size: int | None = None,
    max_workers: int | None = None,
    super_resolution: int = 1,
) -> np.ndarray:
    """Eerfile 0.0.4's ``render``: tifffile decodes frames, numpy sums them."""
    # grab header data
    eer_header = EERHeader.from_file(file)

    # calculate number of output frames from target dose per output frame
    eer_frames_per_output_frame, n_output_frames = frames_per_output_frame(
        eer_header, dose_per_output_frame, total_fluence
    )

    # allocate output array; at super-resolution each axis is capped at the
    # sub-pixel resolution of the file, as tifffile renders it
    h, w = eer_header.image_height_pixels, eer_header.image_width_pixels
    if super_resolution != 1:
        from ._render import read_layout, super_resolution_factors

        hs, vs = super_resolution_factors(read_layout(file), super_resolution)
        h, w = h * vs, w * hs
    image = np.empty(shape=(n_output_frames, h, w), dtype=np.uint16)

    # process frames - either all at once (default) or in chunks if specified
    if chunk_size is None:
        chunk_size = n_output_frames  # Process all frames at once (original behavior)

    for chunk_start in range(0, n_output_frames, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_output_frames)

        try:
            # load only the EER frames needed for this chunk
            first_eer_frame = chunk_start * eer_frames_per_output_frame
            last_eer_frame = min(
                (chunk_end - 1) * eer_frames_per_output_frame
                + eer_frames_per_output_frame,
                eer_header.n_frames,
            )

            # Load only the slice of frames we need for this chunk, with the
            # reference decoder whatever the process-wide backend (the 1x call
            # keeps 0.0.4's signature)
            with _backend.use_backend("reference"):
                if super_resolution == 1:
                    eer_chunk = read_frames(file, first_eer_frame, last_eer_frame)
                else:
                    eer_chunk = read_frames(
                        file,
                        first_eer_frame,
                        last_eer_frame,
                        super_resolution=super_resolution,
                    )

            # process frames in this chunk with threading
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # keep track of frame index for each task
                future_to_idx = {
                    executor.submit(
                        _render_frame,
                        i,
                        chunk_start,
                        eer_frames_per_output_frame,
                        eer_chunk,
                        image.dtype,
                    ): i
                    for i in range(chunk_start, chunk_end)
                }

                # insert results into output array as they complete
                for future in as_completed(future_to_idx):
                    try:
                        image[future_to_idx[future]] = future.result()
                    except Exception as e:
                        logging.error(
                            f"Error processing frame {future_to_idx[future]}: {e}"
                        )
                        raise

            # explicitly delete chunk and force garbage collection
            del eer_chunk
            gc.collect()

        except MemoryError as e:
            logging.error(
                f"Memory error processing chunk {chunk_start // chunk_size + 1}. "
                f"Try reducing chunk_size."
            )
            raise MemoryError(
                f"Insufficient memory to process chunk. "
                f"Try calling render() with a smaller chunk_size parameter. "
                f"Current chunk_size: {chunk_size}, suggested: {chunk_size // 2}"
            ) from e
        except Exception as e:
            logging.error(
                f"Error processing chunk {chunk_start // chunk_size + 1}: {e}"
            )
            raise

    return image


def _render_frame(
    i: int,
    chunk_start: int,
    eer_frames_per_output_frame: int,
    eer_chunk: np.ndarray,
    output_dtype: np.dtype,
) -> np.ndarray:
    """
    Render a single frame from a chunk of EER frames.

    Parameters
    ----------
    i: int
        Frame index in the overall output
    chunk_start: int
        Starting frame index of the current chunk
    eer_frames_per_output_frame: int
        Number of EER frames to combine into one output frame
    eer_chunk: np.ndarray
        Chunk of EER frames to process
    output_dtype: np.dtype
        Data type for the output frame

    Returns
    -------
    frame: np.ndarray
        Rendered frame
    """
    chunk_relative_i = i - chunk_start
    first = chunk_relative_i * eer_frames_per_output_frame
    last = first + eer_frames_per_output_frame
    last = min(last, eer_chunk.shape[0])
    return eer_chunk[first:last].sum(axis=0, dtype=output_dtype)
