"""Pointers to the buffers Python hands a kernel as raw addresses.

    from teamtomo_pointer import pointer_at

    var image = pointer_at[Float32](Int(py=tensor.data_ptr()))
"""


@always_inline
def pointer_at[
    T: AnyType
](address: Int) -> Pointer[T, UntrackedOrigin[mut=True]]:
    """The pointer at `address`, or a dangling one for an empty buffer.

    Torch gives a tensor without elements the address 0, which a `Pointer`
    cannot hold: building one aborts the process. Nothing reads or writes an
    empty buffer, so any non-null pointer stands in for it.
    """
    if address == 0:
        return Pointer[T, UntrackedOrigin[mut=True]].unsafe_dangling()
    return Pointer[T, UntrackedOrigin[mut=True]](unsafe_from_address=address)
