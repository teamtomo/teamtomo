"""The images a movie is rendered into, in the host's memory or a GPU's."""

from max.gpu.host import DeviceBuffer, DeviceContext


struct ImageStack[dtype: DType](Copyable, Movable, Sized):
    """Images of one shape, in one block of memory: image, row, column."""

    var data: List[Scalar[Self.dtype]]
    var n_images: Int
    var height: Int
    var width: Int

    def __init__(out self, n_images: Int, height: Int, width: Int):
        """Images whose pixels are yet to be written."""
        self.data = List[Scalar[Self.dtype]](
            unsafe_uninit_length=n_images * height * width
        )
        self.n_images = n_images
        self.height = height
        self.width = width

    def __len__(self) -> Int:
        return self.n_images

    def __getitem__(
        ref self, image: Int, row: Int, column: Int
    ) -> ref[self.data[0]] Scalar[Self.dtype]:
        assert (
            0 <= image < self.n_images
            and 0 <= row < self.height
            and 0 <= column < self.width
        ), "pixel out of range"
        return self.data[(image * self.height + row) * self.width + column]

    def image(
        ref self, index: Int
    ) -> Span[Scalar[Self.dtype], origin_of(self.data[0])]:
        """The pixels of one image, row by row."""
        var size = self.height * self.width
        return Span(self.data)[index * size : (index + 1) * size]


struct DeviceImageStack[dtype: DType](Movable, Sized):
    """Images of one shape in the memory of a GPU: image, row, column."""

    var ctx: DeviceContext[]
    var buffer: DeviceBuffer[Self.dtype]
    var n_images: Int
    var height: Int
    var width: Int

    def __init__(
        out self,
        ctx: DeviceContext[],
        var buffer: DeviceBuffer[Self.dtype],
        n_images: Int,
        height: Int,
        width: Int,
    ):
        self.ctx = ctx
        self.buffer = buffer^
        self.n_images = n_images
        self.height = height
        self.width = width

    def __len__(self) -> Int:
        return self.n_images

    def to_host(self) raises -> ImageStack[Self.dtype]:
        """A copy in the host's memory, once the GPU has rendered the images."""
        var images = ImageStack[Self.dtype](
            self.n_images, self.height, self.width
        )
        self.ctx.enqueue_copy(images.data.unsafe_ptr(), self.buffer)
        self.ctx.synchronize()
        return images^
