"""Where the pretrained misalignment networks come from, and whom to credit.

The networks are MissAlignment's ``Compact3DConvNet`` scoring network
(Chaillet *et al.*, https://github.com/warpem/miss-alignment, BSD-3-Clause),
pretrained by Mart G. F. So-Last on 54 datasets from the easymode training
collection (https://mgflast.github.io/easymode/models/missalignment/). The
eight checkpoints (``iter1`` ... ``iter8``, one per step of MissAlignment's
iterative alignment schedule) are published in one zip archive in the Hugging
Face repository `mgflast/easymode-v2 <https://huggingface.co/mgflast/easymode-v2>`_.

Weights are not re-hosted: the archive is fetched at runtime from that
repository at a pinned revision and checked against the sha256 that Hugging Face
records for it (its Git LFS object id). Each checkpoint inside it is checked
again before it is loaded. The archive at this revision is byte-identical to the
one MissAlignment's own ``pretrained.py`` pins (revision ``d4e9a07``).
"""

from __future__ import annotations

HF_REPOSITORY = "mgflast/easymode-v2"
HF_REVISION = "709480cd98f050e5e978da7b98064dcfd3a7a32a"
HF_BASE_URL = f"https://huggingface.co/{HF_REPOSITORY}/resolve/{HF_REVISION}/"

ARCHIVE_FILENAME = "missalignment/easymode_missalignment.zip"
ARCHIVE_SHA256 = "7cae259abf7c8c11c90e7a5ae3a588101c5ce1b21d6abd8710e4761e1527b43b"
ARCHIVE_SIZE = 26_582_338
ARCHIVE_ROOT = "easymode_missalignment"

CHECKPOINT_SHA256: dict[int, str] = {
    1: "3300aa840f8872d81942e5aaecf24a7a8f2ece5c285191c8285c7281d7660629",
    2: "ac90e9ad4499f2fec49f43c232a4ae5e3eda48513fc12749d5b20f3687ba85d1",
    3: "de1437a43498f1f162b5b47334efc6e2aa27d5c079b0483a9960aba97d2c5178",
    4: "4e5aa05cda52020fc12f7293fa8adca9ef9d7adce952cbae3464c433ce47e930",
    5: "5a71eac38fea237f2cd7d2e5d89b340990c770bb26404e316bcfa5c4e394916d",
    6: "58ca43829cc1b392074ae0480348e4c889811637036f5bbb9885e53628ccfb62",
    7: "91ebf7c44030b2ba9c4008dc6b868d609cec74d6b2e696f7a0b21edf51ddad6f",
    8: "53fc8da26ecb78c700c21f92803292de32c28b06711dcab5cf036883c0851b98",
}
"""sha256 of ``easymode_missalignment/iter<k>/model.ckpt`` inside the archive."""

ITERATIONS = tuple(CHECKPOINT_SHA256)
DEFAULT_ITERATION = 8

ITERATION_DOWNSAMPLING: dict[int, int] = {
    1: 3,
    2: 2,
    3: 1,
    4: 1,
    5: 1,
    6: 1,
    7: 1,
    8: 1,
}
"""Downsampling of 10 Å/px tilt series each checkpoint was trained and run at.

From the archive's ``inference_config.yaml`` (MissAlignment is run on tilt
series prepared at 10 Å/px): checkpoint ``k`` scores patches at
``10 * ITERATION_DOWNSAMPLING[k]`` Å/px in step ``k`` of the schedule.
"""

WEIGHTS_LICENSE = (
    "GPL-3.0 (as stated on the Hugging Face model card and in MissAlignment's docs)"
)

MISSALIGNMENT_URL = "https://github.com/warpem/miss-alignment"
EASYMODE_URL = "https://github.com/mgflast/easymode"
EASYMODE_DOCS_URL = "https://mgflast.github.io/easymode/models/missalignment/"

MISSALIGNMENT_CITATION = (
    "Chaillet, van Loenhout, Leung, Burt & Tegunov (2026). MissAlignment teaches "
    "itself better cryo-ET tilt-series alignment by making it worse. bioRxiv. "
    "https://doi.org/10.64898/2026.04.29.721716"
)
EASYMODE_CITATION = (
    "So-Last, Hale, Burt & Allegretti (2026). easymode: general pretrained "
    "networks for cellular cryo-ET. bioRxiv. "
    "https://doi.org/10.64898/2026.05.19.726344"
)
