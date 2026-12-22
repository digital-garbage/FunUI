"""Everyday things, events and camera moves, each a few words long: the measure for links, never drawn for a clip.

How strongly a prompt lights up one of the user's phrases only says something beside what it does to many ordinary ones.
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
an old man in the background, an old woman in the background, a couple in the background, a crowd in the background, friends in the background, a stranger in the background,
a dancer in the background, a musician in the background, a police officer in the background, a doctor in the background, a cook in the background, passengers in the background, spectators in the background, a coach in the background
a ball, a kite, a rope, a bucket, a paper lantern, a tent, a picnic blanket, a wedding, a parade, a street festival, a hospital, a library, a museum, a theater stage, a circus, a gym, a boxing ring, a swimming pool, a football field, a workshop, a robot, a sword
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

LOOK = _list("""
has a red dress, has a white shirt, has a leather jacket, has a long coat, has a dark suit, has blue jeans, has a knitted sweater, has a short skirt, has a straw hat, has a baseball cap, has a wool scarf, has leather gloves, has heavy boots, has high heels, has a uniform, has an apron, has a silk robe, has a swimsuit
has round glasses, has dark sunglasses, has a gold necklace, has silver earrings, has a wrist watch, has a small backpack, has a leather bag, has an umbrella, has a mask, has a helmet, has shining armor
has long black hair, has short blond hair, has curly red hair, has grey hair, has a ponytail, has a thick beard, has a mustache, has green eyes, has tired eyes, has freckles, has a scar, has a tattoo, has red lipstick, has dirty hands
looks muscular, looks slim, looks tall, looks elegant, looks shy, looks confident, looks nervous, looks cheerful, looks sad, looks angry, looks exhausted, looks calm, looks mysterious, looks proud
""")

SOUND = _list("""
distant thunder, heavy rain, strong wind, a light breeze, ocean waves, a crackling fire, rustling leaves, birds singing, a barking dog, a purring cat, buzzing insects, dripping water, splashing water
footsteps on wood, footsteps on gravel, a creaking door, a slamming door, a ticking clock, a ringing phone, a church bell, breaking glass, clinking glasses, rustling paper, a humming machine, distant traffic, a passing car, a roaring engine, a passing train, a siren
quiet breathing, heavy breathing, a deep sigh, soft laughter, loud laughter, quiet sobbing, a whisper, a heartbeat, voices of a crowd, applause, cheering, soft piano music, slow jazz, a guitar, a violin, electronic music, drums, an orchestra, a soft melody, silence
""")

STYLE = _list("""
soft warm light, cold blue light, harsh light, golden evening light, dim light, bright daylight, neon light, high contrast, deep shadows, soft shadows
muted colors, bright saturated colors, pastel colors, black and white, warm tones, natural colors, film grain, motion blur, sharp details, natural skin texture, realistic, photorealistic
a tense mood, a dreamy mood, a cozy atmosphere, a gloomy atmosphere, a romantic mood, a playful mood, a quiet and sad mood, an epic look, a cinematic look, a documentary style, a film noir style, an anime style, a vintage look, a watercolor style, slow pacing, energetic pacing
""")

KINDS = ("scene", "action", "camera", "look", "sound", "style")
LEAD = {"scene": "A photo of", "action": "The subject", "camera": "In this shot", "look": "The subject", "sound": "The sound of", "style": "The video has"}      # read with the phrase, then left out
ALL = tuple((kind, phrase) for kind, phrases in zip(KINDS, (SCENE, ACTION, CAMERA, LOOK, SOUND, STYLE)) for phrase in dict.fromkeys(phrases))
PLAIN = "In the video:"                                                  # read before a phrase when its kind is the question


def key(phrase):
    """A stable number for a phrase, kept beside a rated clip instead of the words."""
    return int.from_bytes(hashlib.blake2b(phrase.encode(), digest_size=7).digest(), "big")


KEYS = tuple(key(phrase) for _, phrase in ALL)
