"""What the text reader is asked about: everyday things, events and camera moves, each a few words long.

This is a vocabulary, not a menu. Which of these a clip gets is decided by what its prompt lights up in the reader and by ratings.
People stand in the background, so that they join the ones a prompt asks for instead of replacing them.
"""
import hashlib


def _list(text):
    return tuple(p for p in (part.strip() for part in text.replace("\n", ",").split(",")) if p)


SCENE = _list("""
a loaf of bread, a cup of coffee, a teapot, a bowl of soup, a birthday cake, a glass of wine, a bottle, a basket of apples, a plate of food, a kitchen table, a restaurant table, a market stall
a wooden chair, an old armchair, a bed, a lamp, a candle, a mirror, a clock on the wall, a window, an open door, a curtain, a carpet, a staircase, a fireplace, a bookshelf, a ladder, a bench
a suitcase, a backpack, an umbrella, a hat, a long coat, a red scarf, a pair of shoes, a pair of glasses, a necklace, a ring, a letter, a newspaper, an open book, a photograph, a painting, a map, a ticket, a key, a coin, a flag, a mask
a guitar, a piano, a violin, a drum, an old radio, a television, a telephone, a computer screen, a camera, a microphone, a neon sign, a poster on the wall, a chess board, a deck of cards
a car, a bus, a truck, a bicycle, a motorcycle, a train, a tram, an airplane in the sky, a helicopter, a sailing boat, a ship, a tractor, a horse cart, a hot air balloon, a rocket
a bridge, a winding road, a tunnel, a harbor, an airport, a railway platform, a lighthouse, a castle, a church, a tower, a factory, a barn, a ruined building, a skyscraper, a narrow alley, a fountain, a statue, a garden, a wooden fence, a graveyard
a tall tree, a field of flowers, tall grass, falling leaves, a dense forest, a mountain range, green hills, a river, a lake, ocean waves, a sandy beach, a desert, a cave, a waterfall, rocks, ice, deep snow, a muddy path
falling rain, rain on a window, a thunderstorm, a flash of lightning, thick fog, heavy clouds, a rainbow, a sunset, a sunrise, a full moon, a starry sky, strong wind, falling snow, puddles, drifting smoke, steam, a campfire, sparks, floating dust, bubbles, confetti, fireworks
warm sunlight, cold moonlight, candlelight, deep shadows, a single spotlight, neon light, a bright light behind the subject, light through the blinds, a flickering light, a long shadow, a reflection in the water, a reflection in glass, darkness
a dog, a cat, a horse, a cow, a flock of birds, a pigeon, an owl, an eagle, a butterfly, a bee, a spider, a frog, a rabbit, a fox, a wolf, a bear, a mouse, a school of fish, a whale, a dolphin, a chicken
a child in the background, an old man in the background, an old woman in the background, a couple in the background, a crowd in the background, friends in the background, a family in the background, a stranger in the background,
a dancer in the background, a musician in the background, a police officer in the background, a doctor in the background, a cook in the background, passengers in the background, spectators in the background, a coach in the background
a ball, a kite, a swing, a teddy bear, a rope, a bucket, a paper lantern, a tent, a picnic blanket, a merry-go-round, a wedding, a parade, a street festival, a school, a hospital, a library, a museum, a theater stage, a circus, a gym, a boxing ring, a swimming pool, a football field, a workshop, a robot, a sword
tears, sweat, a scar, wet hair, hair in the wind, trembling hands, a nervous smile, an empty chair, a broken window, a pile of clothes, dirty dishes, a dusty shelf
""")

ACTION = _list("""
starts running, slowly turns around, looks over the shoulder, looks straight into the camera, looks up at the sky, looks down, looks away, closes the eyes, opens the eyes wide, smiles, bursts into laughter, starts to cry, wipes a tear, sighs deeply, shouts, whispers something
leans forward, leans back, steps closer, walks away, walks toward the camera, stumbles, falls down, jumps, climbs up, spins around, dances, stretches, shivers, freezes in place
raises a hand, waves, points at something, claps, reaches out, picks something up, puts something down, throws something, catches something, drops something, opens a door, closes a door, pushes something away, pulls something closer, holds something tightly
hugs someone, kisses someone, shakes hands, whispers to someone, is comforted by someone, plays with someone, chases something, hides, searches for something, waits, listens carefully, falls asleep, eats, drinks, reads, writes, sings, plays music, lights a candle
shakes the head, nods, scratches the head, covers the face, brushes the hair aside, adjusts the clothes, takes off a hat, puts on a coat, jumps into water, splashes water, kicks a ball, swims, flies away, splashes through a puddle, disappears in smoke, is startled by a noise
""")

CAMERA = _list("""
the camera slowly moves in, the camera quickly moves in, the camera slowly moves back, the camera zooms in on the face, the camera zooms in on the eyes, the camera zooms in on the hands, the camera zooms in on a small detail, the camera zooms out and shows the whole place
the camera pans to the left, the camera pans to the right, the camera tilts up, the camera tilts down, the camera circles around the subject, the camera follows from behind, the camera moves alongside the subject, the camera rises high above the scene, the camera flies over the place
the camera shakes in the hand, the camera looks up from the ground, the camera looks straight down from above, the camera looks through a window, the camera looks over a shoulder, the camera passes behind an object, the camera rolls to one side
the focus shifts from the front to the back, the background is blurred, a wide shot of the whole place, an extreme close-up, a view through the eyes of the subject, a cut to another angle, the scene is in slow motion, a silhouette against the light, a shot in a mirror
""")

KINDS = ("scene", "action", "camera")
LEAD = {"scene": "A photo of", "action": "The subject", "camera": "In this shot"}      # read with the phrase, then left out
ALL = tuple((kind, phrase) for kind, phrases in zip(KINDS, (SCENE, ACTION, CAMERA)) for phrase in dict.fromkeys(phrases))

# Ordinary prompts. A phrase counts for a clip only as far as its prompt lights it up more than these do.
USUAL = (
    "A dog sits on a grassy field.", "A woman walks down a busy street.", "A boat floats on a calm lake.", "An old man reads a newspaper in a cafe.",
    "A car drives along a mountain road at night.", "Two friends talk in a kitchen.", "A child builds a sandcastle.", "A city skyline in the evening.",
    "A musician plays on a small stage.", "A cat sleeps on a sofa.", "A soldier stands guard in the snow.", "A close-up of a flower in the rain.",
    "A scientist works in a laboratory.", "A football player runs across the field.", "An astronaut floats in space.", "A chef prepares a meal.",
    "A castle on a hill in the fog.", "A girl looks out of a train window.", "A robot repairs a machine.", "A portrait of a man in a dark room.",
    "Waves hit the rocks.", "A teacher writes on a blackboard.", "A crowd dances in a club.", "A wizard opens an ancient book.")


def key(phrase):
    """A stable number for a phrase, kept beside a rated clip instead of the words."""
    return int.from_bytes(hashlib.blake2b(phrase.encode(), digest_size=7).digest(), "big")


KEYS = tuple(key(phrase) for _, phrase in ALL)
