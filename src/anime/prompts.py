"""Curated prompt templates for anime-to-realistic humanization.

These prompts address the key challenges of anime-to-real conversion:
- Anime eyes are unnaturally large → explicitly request realistic proportions
- Anime skin is flat/smooth → request natural skin texture
- Anime expressions are exaggerated → request natural expression
"""

POSITIVE_PROMPT = (
    "portrait of a real human, photorealistic, ultra detailed skin texture, "
    "natural skin pores, subsurface scattering, realistic eye proportions, "
    "natural iris and pupil, 85mm portrait lens, professional studio lighting, "
    "8k resolution, human face, realistic hair, natural body proportions, "
    "cinematic photography, shallow depth of field"
)

NEGATIVE_PROMPT = (
    "anime, cartoon, illustration, drawing, manga, 2d, flat shading, "
    "oversized eyes, unrealistic proportions, painting, sketch, "
    "deformed, ugly, blurry, low quality, doll, plastic skin, "
    "smooth skin, fake, cgi, 3d render, illustration style, animated, "
    "artistic, fantasy creature, elf ears, unnatural eye color glow"
)

# For characters with specific hair colors - add to positive prompt
HAIR_COLOR_HINTS = {
    "blue": "natural blue-dyed hair, professional hair coloring",
    "pink": "natural pink-dyed hair, professional salon hair",
    "purple": "natural purple-dyed hair, vibrant hair color",
    "silver": "silver or platinum blonde hair, natural hair color",
    "white": "white or very pale blonde hair, natural albino or dyed",
    "red": "vibrant red hair, natural auburn or dyed red",
    "green": "green-dyed hair, avant-garde hair color",
    "black": "natural black hair, dark hair",
    "brown": "natural brown hair, brunette",
    "blonde": "natural blonde hair",
}


def build_prompt(
    base_positive: str = POSITIVE_PROMPT,
    base_negative: str = NEGATIVE_PROMPT,
    extra_positive: str = "",
    extra_negative: str = "",
) -> tuple[str, str]:
    """Build final (positive, negative) prompt pair."""
    pos = base_positive
    if extra_positive:
        pos = f"{pos}, {extra_positive}"

    neg = base_negative
    if extra_negative:
        neg = f"{neg}, {extra_negative}"

    return pos, neg
