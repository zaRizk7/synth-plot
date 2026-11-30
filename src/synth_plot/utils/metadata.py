"""Build Python metadata for record fields."""

from msgspec import Meta


def describe_field(description: str) -> Meta:
    """Attach a field description without adding it to JSON Schema.

    Args:
        description: Short explanation of the field's meaning and units.

    Returns:
        Field metadata for use with Annotated.
    """
    return Meta(extra={"description": description})
