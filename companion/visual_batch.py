"""Share repeated image encodings within one Qwen3-VL request."""

from contextlib import contextmanager


def image_indices(images):
    """Only reuse identical objects. Similar-looking crops can be different tracks."""
    unique, first, order = {}, [], []
    for index, image in enumerate(images):
        key = id(image)
        if key not in unique:
            unique[key] = len(first)
            first.append(index)
        order.append(unique[key])
    return first, order


@contextmanager
def shared_images(model, images):
    """Run the vision tower once per image, retaining all language prompt positions.

    The single-request worker uses the pinned Transformers 4.57.3 tower. Only
    equal-sized image batches are supported. Restore both the final vision
    features and every intermediate layer used by the language decoder.
    """
    first, order = image_indices(images)
    if len(first) == len(order) or len({image.size for image in images}) != 1:
        yield
        return
    import torch

    tower = model.model.visual
    device = model.device
    keep = torch.tensor(first, device=device)
    restore = torch.tensor(order, device=device)

    def select(module, args, kwargs):
        pixels, = args
        grid = kwargs["grid_thw"]
        if len(grid) != len(order):
            raise ValueError("Unexpected vision batch size")
        unique = pixels.unflatten(0, (len(order), -1)).index_select(0, keep)
        return (unique.flatten(0, 1),), dict(kwargs, grid_thw=grid.index_select(0, keep))

    def expand(module, args, output):
        def repeat(features):
            rows = features.unflatten(0, (len(first), -1))
            return rows.index_select(0, restore).flatten(0, 1)

        final, layers = output
        return repeat(final), [repeat(layer) for layer in layers]

    before = tower.register_forward_pre_hook(select, with_kwargs=True)
    try:
        after = tower.register_forward_hook(expand)
        try:
            yield
        finally:
            after.remove()
    finally:
        before.remove()
