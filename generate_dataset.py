"""Generates the synthetic dataset for 'The Last Letter' (60 scenes).

Creates:
  - data/scenes.json       (10 episodes x 6 scenes = 60 scenes)
  - data/ground_truth.json (7 planted contradictions + 2 false-positive traps)
  - data/test_queries.json (20 queries: 12 error, 2 trap, 6 clean)

Run once from script-continuity/:
  python generate_dataset.py
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def make_scene(
    episode: int,
    scene_number: int,
    location: str,
    time_of_day: str,
    characters: list[str],
    text: str,
) -> dict:
    return {
        "scene_id": f"E{episode:02d}_S{scene_number:02d}",
        "episode": episode,
        "scene_number": scene_number,
        "location": location,
        "time_of_day": time_of_day,
        "characters": characters,
        "text": text.strip(),
    }


SCENES: list[dict] = [
    # =========================================================================
    # EPISODE 1: The Funeral
    # Key facts: Raghav died LAST MONDAY. Silver watch buried with him (E01_S06).
    # Meera finds a sealed letter and hides it (E01_S05). Arjun does NOT know.
    # =========================================================================
    make_scene(
        1, 1, "Nandipuram railway station, platform one", "Morning",
        ["Arjun", "Meera"],
        # PLANTED ERROR #7 (timeline - anchor): Raghav died LAST MONDAY
        "Steam curls from the morning express as Arjun steps off the train carrying a worn leather duffel bag. "
        "He pauses, taking in the faded yellow signboard of Nandipuram after three years away in the city. "
        "Meera hurries down the platform, her dark saree dusted from the walk, eyes swollen from crying. "
        "They embrace silently beside a stack of wooden crates.\n"
        'ARJUN: "I took the earliest train I could book, Meera. How are you holding up?"\n'
        'MEERA: "It still feels unreal. Dad died last Monday, Arjun, and the house has been silent ever since."\n'
        'ARJUN: "Last Monday... I only got your telegram two days ago. The phone lines were dead."\n'
        'MEERA: "Come home. Grandmother has been asking for you every single hour."',
    ),
    make_scene(
        1, 2, "Rao family house, courtyard", "Morning",
        ["Arjun", "Meera", "Kamala", "Suresh"],
        "White jasmine garlands hang across the teak doorway as neighbors sit quietly on woven mats. "
        "Old servant Suresh carries brass tumblers of lukewarm water across the stone courtyard. "
        "Kamala sits upright on a wooden charpai, her cloudy eyes fixed straight ahead, listening carefully "
        "to footsteps approaching across the tiles. Arjun crouches beside her and takes her frail hands.\n"
        'KAMALA: "I know those boots. Heavy on the left heel. My Arjun has finally come back to Nandipuram."\n'
        'ARJUN: "I am right here, Grandmother. You recognized me before I even spoke a word."\n'
        'SURESH: "The mourners will gather by noon, sir. The priest asked us to keep the lamp lit."\n'
        'MEERA: "Let him wash up first, Suresh. It has been a long journey home."',
    ),
    make_scene(
        1, 3, "Rao family house, study", "Afternoon",
        ["Arjun", "Meera"],
        "Dust motes drift through tall shuttered windows inside Raghav's cramped study. "
        "Ledger books, rolled land surveys, and faded ink bottles crowd the sagging rosewood desk. "
        "Arjun trails his fingers along the empty brass paperweight while Meera folds a cotton shawl "
        "draped across the chair back. The smell of old paper and sandalwood fills the quiet room.\n"
        'ARJUN: "He spent half his life in this chair fighting over those banyan-grove plots."\n'
        'MEERA: "Even during his fever he kept checking boundary maps. He never trusted Dev Malhotra."\n'
        'ARJUN: "Once the rituals finish, I am going to inspect the revenue office myself. I owe him that."\n'
        'MEERA: "Just rest tonight, Arjun. Tomorrow we will face the paperwork and the town."',
    ),
    make_scene(
        1, 4, "Rao family house, veranda", "Afternoon",
        ["Arjun", "Rohan"],
        "Under the shade of a mango tree, Rohan leans against a painted pillar, spinning his bicycle bell nervously. "
        "He rushes forward and clasps Arjun's shoulder the moment Arjun steps onto the veranda. "
        "Outside the low compound wall, bells ring from passing bullock carts heading toward the market road. "
        "The childhood friends share a somber grin before turning serious.\n"
        'ROHAN: "I am truly sorry, Arjun. Your father taught half this town how to read a fair contract."\n'
        'ARJUN: "Thank you, Rohan. It feels strange coming back here with his chair empty."\n'
        'ROHAN: "If you need eyes around town, I know every lane and every tea stall in Nandipuram."\n'
        'ARJUN: "Good. Keep your ears open about Dev Malhotra. Something about this land sale smells wrong."',
    ),
    make_scene(
        1, 5, "Rao family house, study", "Evening",
        ["Meera"],
        # Secret setup: Meera finds the sealed letter and hides it. Arjun does NOT know.
        "Alone in the dim study, Meera crouches to straighten a loose floorboard beneath Raghav's bookshelf. "
        "Her fingers brush a thick cream envelope sealed with red wax and tucked inside a tin tobacco box. "
        "She turns it over silently: Raghav's slanted handwriting bears her name on the front. "
        "Glancing toward the hallway to confirm Arjun is asleep downstairs, she slips the unopened envelope "
        "inside the deep fold of her saree.\n"
        'MEERA: (whispering) "What were you hiding down here, Dad? Why did you address it only to me?"\n'
        "She breathes sharply as floorboards creak in the corridor outside, then presses the tin shut "
        "and pushes the bookshelf back into place before snuffing the oil lamp.\n"
        'MEERA: (softly) "I cannot tell Arjun yet. Not until I read it myself."',
    ),
    make_scene(
        1, 6, "Nandipuram cemetery", "Dusk",
        ["Arjun", "Meera", "Kamala", "Rohan", "Suresh"],
        # PLANTED ERROR #2 (object - anchor): Silver watch is buried with Raghav
        "Orange dusk fades behind the tamarind trees as the final prayers end beside the open grave. "
        "Arjun kneels by the rosewood coffin, his knuckles pale as he unclasps Raghav's beloved silver watch "
        "with the cracked glass and engraved initials 'R.R.' from his pocket. Gently, he places the silver watch "
        "inside the coffin beside his father's folded hands. The undertakers lower the lid and nail it shut.\n"
        'ARJUN: "He wore that silver watch every day for thirty years. He would want it buried with him."\n'
        'MEERA: "You are right. Let it stay with him beneath the soil."\n'
        'ROHAN: "Rest in peace, uncle. Everything you built will be defended."\n'
        "Shovels of damp red earth thud heavily over the sealed coffin until the mound is complete.",
    ),

    # =========================================================================
    # EPISODE 2: The Hidden Drawer
    # Key facts: Meera reads letter & locks in her drawer (only key is hers).
    # Inspector Vikram says he has NEVER MET Dev (E02_S04).
    # =========================================================================
    make_scene(
        2, 1, "Rao family house, Meera's bedroom", "Night",
        ["Meera"],
        "A single brass lamp throws amber light across Meera's wooden desk. She checks that her bedroom door "
        "is bolted, then carefully breaks the red wax seal on the cream envelope she found earlier. "
        "Inside sits two closely written pages in Raghav's neat blue ink, accompanied by a faded receipt copy. "
        "As her eyes scan down the paragraphs, her hand rises to cover her trembling mouth.\n"
        'MEERA: (whispering) "He forged Dad\'s thumbprint on the transfer deed... Dev stole the entire western acre."\n'
        "She refolds the letter, places it inside the bottom drawer of her desk, turns the iron key twice, "
        "and drops the only key on a thin silver chain around her neck.\n"
        'MEERA: (softly) "Only I hold this key. Nobody else in this house can see this yet."',
    ),
    make_scene(
        2, 2, "Rao family house, kitchen", "Morning",
        ["Arjun", "Meera"],
        "Steam curls from a tin kettle over the clay stove while Meera packs two steel tiffin boxes for school. "
        "Arjun leans against the doorway with a notebook tucked under his arm, watching the tired dark circles "
        "beneath his sister's eyes. Neither mentions anything hidden upstairs; the morning feels careful and strained.\n"
        'ARJUN: "You are heading back to teaching already? You barely slept two hours."\n'
        'MEERA: "My students have exams next week. Routine keeps my head from spinning, Arjun."\n'
        'ARJUN: "I am riding to the police station first, then the land registry. Want me to drop you?"\n'
        'MEERA: "No, take the blue Ambassador yourself. I prefer walking with the other teachers."',
    ),
    make_scene(
        2, 3, "Nandipuram primary school, staffroom", "Midday",
        ["Meera"],
        "Chalk dust lingers on Meera's fingertips as she sits alone at a long bench grading neat arithmetic notebooks. "
        "Every few seconds her hand rises unconsciously to touch the iron drawer key hidden beneath her collar. "
        "Outside the barred window, children laugh in the sunlit courtyard beneath a neem tree. "
        "A faint shadow crosses the frosted glass, making her tense and tuck the key deeper under her dupatta.\n"
        'MEERA: (to herself) "If Dev finds out Dad kept proof, he will come straight to our house."\n'
        'MEERA: (quietly) "Should I show Arjun tonight? No, he is reckless like a journalist chasing headlines."\n'
        "She closes her red pen firmly and presses her palms against the cool table edge, trying to steady her pulse.",
    ),
    make_scene(
        2, 4, "Nandipuram police station, Vikram's office", "Afternoon",
        ["Arjun", "Vikram"],
        # PLANTED ERROR #5 (dialogue - anchor): Vikram claims he has NEVER MET Dev
        "A squeaking ceiling fan pushes warm air across stacked khaki case files inside Inspector Vikram's office. "
        "Arjun sits on a wooden stool across from the broad-shouldered officer, tapping his reporter's notepad. "
        "Vikram leans back, folding thick arms across his khaki uniform shirt as he listens to Arjun's suspicions "
        "about irregular signatures on the Rao family land sale.\n"
        'ARJUN: "Before I write anything, I have to ask plainly. Do you know Dev Malhotra personally?"\n'
        'VIKRAM: "Never heard his name before last week, son. I have never met Dev Malhotra in my life."\n'
        'ARJUN: "Never? Not even at the district council dinner or the market opening?"\n'
        'VIKRAM: "Not once. Look, bring me signed paperwork and I will open a proper inquiry."',
    ),
    make_scene(
        2, 5, "Rao family house, hallway", "Evening",
        ["Arjun", "Meera", "Kamala"],
        "Evening shadows lengthen across the hallway tiles as Meera steps out of her bedroom and locks the door carefully. "
        "Arjun passes carrying two dusty ledgers from the downstairs storeroom, pausing at the faint metallic click "
        "of her key chain slipping back beneath her collar. Kamala listens from her chair near the window, "
        "tapping her bamboo cane gently against the floor.\n"
        'ARJUN: "Why are you locking your own bedroom door inside our house, Meera?"\n'
        'MEERA: "Just keeping my school exam papers safe from the stray breeze and dust."\n'
        'KAMALA: "Secrets lock faster than doors, children. Your father hated whispered hallways."\n'
        'MEERA: "No secrets, Grandmother. Just tired nerves after a long week."',
    ),
    make_scene(
        2, 6, "Dev Malhotra's bungalow, balcony", "Night",
        ["Dev"],
        "Far above the lit lane of Nandipuram, Dev Malhotra swirls amber whiskey in a crystal glass on his marble balcony. "
        "Below in the driveway, two hired guards smoke beneath the halogen gate light beside a white jeep. "
        "Dev checks a folded yellow ledger bearing the stamp of the Rao western acreage and smiles thinly into the dark. "
        "A landline rings indoors; he answers on the balcony extension.\n"
        'DEV: "Yes, Arjun Rao is back from the city. Let him walk around the registry office all he wants."\n'
        'DEV: "No paper trail remains down there. I made sure every copy vanished six months ago."\n'
        'DEV: "Keep watching the house after midnight. Just in case old Raghav left something sloppy behind."',
    ),

    # =========================================================================
    # EPISODE 3: The Land
    # Key facts: Arjun visits the land & Dev's office. Kamala is BLIND (E03_S03).
    # Arjun drives the family's blue Ambassador car.
    # =========================================================================
    make_scene(
        3, 1, "Banyan-grove farmland, Nandipuram outskirts", "Morning",
        ["Arjun"],
        "Early mist clings to rows of neglected tamarind saplings beyond the cracked stone boundary wall. "
        "Arjun parks the family's old blue Ambassador car under a wide banyan tree, shuts the driver's door "
        "with a familiar metallic clank, and walks along the mud ridge. Fresh iron survey stakes painted red "
        "cut straight across what used to be his father's fertile eastern field.\n"
        'ARJUN: "The old stone pillar used to mark the canal. Someone pushed these stakes fifty yards inward."\n'
        "He crouches to snap photographs with his battered film camera, jotting compass bearings and stake numbers "
        "inside his notebook while sparrows chatter overhead.\n"
        'ARJUN: (quietly) "Dev Malhotra didn\'t just buy this parcel. He swallowed the whole ridge."\n'
        "Dust rises behind him as a distant tractor engine rattles past the fence.",
    ),
    make_scene(
        3, 2, "Dev Malhotra's office, market square", "Late Morning",
        ["Arjun", "Dev"],
        "Polished teak desks and an oversized brass nameplate dominate Dev's air-conditioned office above the grain market. "
        "Dev rises smoothly from a leather swivel chair, smiling warmly as he gestures Arjun toward a velvet couch. "
        "Arjun declines the offered cup of cardamom tea and sets a rough sketch of the displaced stakes squarely "
        "between them on the glass coffee table.\n"
        'DEV: "Arjun, my boy. Your father was a stubborn gentleman, though we settled the deed cleanly."\n'
        'ARJUN: "The boundary stakes sit fifty yards past the canal stone. That land was never yours to claim."\n'
        'DEV: "Surveyors measure better than nostalgic sons. Enjoy your stay in Nandipuram and drop the grudge."\n'
        'ARJUN: "I am a journalist, Mr. Malhotra. Grudges fade, but land records stay stubborn."',
    ),
    make_scene(
        3, 3, "Rao family house, living room", "Evening",
        ["Kamala", "Arjun"],
        # PLANTED ERROR #6 (character trait - anchor): Kamala is completely BLIND
        "Oil lamps flicker gently against lime-washed walls as crickets begin their chorus outside the veranda. "
        "Kamala sits curled in her cane armchair, gently turning an old brass bangle between her wrinkled fingers. "
        "Completely blind since the cataracts stole her sight five years ago, she keeps her pale eyes turned calmly "
        "toward the ceiling while Arjun sits cross-legged on the rug beside her knees.\n"
        'ARJUN: "Did Dad ever mention signing over the western field to Dev before he fell ill?"\n'
        'KAMALA: "Never. I lost my sight five years back, Arjun, not my ears. I heard Raghav refuse Dev twice."\n'
        'ARJUN: "He came right into our courtyard?"\n'
        'KAMALA: "Yes. Even blind as I am, I can still recognize a dishonest man\'s soft voice from the gate."',
    ),
    make_scene(
        3, 4, "Main market road, Nandipuram", "Dusk",
        ["Arjun", "Rohan"],
        "Neon bulbs buzz alive above spice stalls and bicycle repair shops as Arjun steers the blue Ambassador slowly "
        "through evening market traffic. He pulls over beside Rohan's stationery shop and leans across the passenger seat, "
        "gesturing for his friend to hop in. The engine idles with a steady, reassuring purr beneath the chipped blue hood.\n"
        'ROHAN: "This old blue Ambassador still starts on the first crank! Your dad kept that engine spotless."\n'
        'ARJUN: "Heavy as a tank, drinks petrol like water, and gets me everywhere without a single complaint."\n'
        'ROHAN: "So how did Dev react when you waved those survey numbers in his face?"\n'
        'ARJUN: "Smiled like a shark. Pull your shutter down—let us drive past the revenue clerk\'s lane."',
    ),
    make_scene(
        3, 5, "Revenue office courtyard", "Night",
        ["Arjun", "Rohan"],
        "Iron padlocks gleam faintly on the tall timber doors of the deserted revenue office. "
        "Arjun and Rohan stand quietly by the brick wall while streetlamps cast long shadows across scattered dry leaves. "
        "From across the lane, a tea-stall owner locks his wooden shutters and glances nervously toward their blue Ambassador "
        "parked beneath the gulmohar tree.\n"
        'ROHAN: "Notice how quiet the clerk gets whenever anyone says Malhotra\'s name out loud?"\n'
        'ARJUN: "He locked up two hours early today. People in this town are scared of Dev."\n'
        'ROHAN: "Come back at nine tomorrow morning with your press card. He cannot turn away a reporter in daylight."\n'
        'ARJUN: "Good call. Wait—someone just turned off the upstairs office light inside."',
    ),
    make_scene(
        3, 6, "Rao family house, driveway", "Night",
        ["Arjun", "Meera"],
        "Gravel crunches softly as Arjun parks the blue Ambassador beneath the corrugated tin carport and kills the headlights. "
        "Meera waits on the front step wrapped in a shawl, watching her brother stride up with dust on his shoes. "
        "Neither hears the low hum of an unfamiliar scooter pausing briefly at the darkened crossroads down the lane.\n"
        'MEERA: "You stayed out past ten again. Did you speak directly to Dev Malhotra?"\n'
        'ARJUN: "I did. He offered me tea and warned me to stay out of old deeds."\n'
        'MEERA: "Please be careful, Arjun. Dev owns half the contractors in this district."\n'
        'ARJUN: "Do not worry. Tomorrow I am checking every deed file in that office."',
    ),

    # =========================================================================
    # EPISODE 4: Old Friends
    # Key facts: Rohan claims he NEVER LEFT Nandipuram (E04_S02).
    # PLANTED ERROR #1 (E04_S05): Arjun mentions "Dad's letter" BEFORE E06!
    # =========================================================================
    make_scene(
        4, 1, "Rohan's stationery shop, back room", "Morning",
        ["Arjun", "Rohan"],
        "Stacks of ruled registers, twine bundles, and dusty carbon-copy boxes line the cramped back room of Rohan's shop. "
        "Rohan brews two glasses of strong ginger tea on a kerosene burner while Arjun spreads hand-drawn maps of "
        "the Rao farmland across the scarred wooden counter. Sunlight slips through a high barred vent overhead.\n"
        'ROHAN: "I pulled old market receipts from my father\'s trunk. Three traders saw Dev\'s surveyor here in March."\n'
        'ARJUN: "That was two months before the deed date Dev keeps quoting. Brilliant work, Rohan."\n'
        'ROHAN: "This is the first solid trail we have found. Do you think Vikram will finally listen?"\n'
        'ARJUN: "Only if we hand him dates and witnesses he cannot brush aside."',
    ),
    make_scene(
        4, 2, "Rohan's stationery shop, front counter", "Morning",
        ["Arjun", "Rohan"],
        # PLANTED ERROR #4 (dialogue - anchor): Rohan says he NEVER LEFT Nandipuram
        "Schoolchildren drop coins on the glass counter for sharpened pencils before hurrying out into the bright street. "
        "Arjun flips through a yellowed town directory resting beside the inkstand, pausing over an old faded postcard "
        "pinned behind the shelf of ledgers. He smiles at his friend, leaning his elbows comfortably against the counter edge.\n"
        'ARJUN: "Ever regret staying here after high school instead of moving to the city like I did?"\n'
        'ROHAN: "Not for a single day. I have never left Nandipuram—not even for a weekend trip."\n'
        'ARJUN: "Never once? Not even to visit your cousins or attend college outside?"\n'
        'ROHAN: "Never stepped past the railway bridge. This town is the only world I have ever known."',
    ),
    make_scene(
        4, 3, "Nandipuram tea stall, bus stand", "Midday",
        ["Arjun", "Rohan"],
        "Wooden benches creak under truck drivers eating spicy poha beside the bustling bus stand. "
        "Arjun and Rohan sip from tiny clay cups while keeping a quiet eye on two men in crisp white shirts "
        "whispering near the depot ticket counter. A loudspeaker crackles out departure times for the district highway bus.\n"
        'ROHAN: "Keep your voice low. The taller man near the bench works for Dev Malhotra\'s transport depot."\n'
        'ARJUN: "He has been glancing over at us since we turned off the main street."\n'
        'ROHAN: "He probably knows your face already. Dev keeps eyes everywhere near the bus stand."\n'
        'ARJUN: "Let us pay and split up down the bazaar lane. Meet me at my house after dusk."',
    ),
    make_scene(
        4, 4, "Rao family house, garden", "Afternoon",
        ["Meera", "Kamala"],
        "Cool shade falls beneath the guava trees as Meera sweeps fallen blossoms from the narrow brick pathway. "
        "Kamala sits nearby peeling warm boiled potatoes purely by practiced touch, humming an old temple tune softly. "
        "Meera slows her broom, glancing toward the empty front gate before stepping closer to her grandmother.\n"
        'MEERA: "Grandmother, if Dad left something dangerous behind... should we burn it or turn it in?"\n'
        'KAMALA: "Your father never hid things out of fear, Meera. He hid them for the right moment."\n'
        'MEERA: "Arjun is digging straight into Dev\'s path. I am terrified they will hurt him."\n'
        'KAMALA: "Then stop carrying the weight alone, child. Tell your brother when your heart steadies."',
    ),
    make_scene(
        4, 5, "Rao family house, living room", "Evening",
        ["Arjun", "Rohan"],
        # PLANTED ERROR #1 (character_knowledge - conflict): Arjun knows about "Dad's letter" BEFORE E06!
        "The evening breeze rattles the wooden shutters while Arjun paces between the sofa and the tall bookshelf. "
        "Rohan sits near the table checking his penciled timeline of Dev's survey trips and depot payments. "
        "A half-empty carafe of water sweats on the coaster between them as dusk turns the windowpanes indigo.\n"
        'ARJUN: "None of the revenue dates match up. Tomorrow I am going straight back to Inspector Vikram."\n'
        'ROHAN: "He will just ask for hard signatures again, Arjun. What else can we prove tonight?"\n'
        'ARJUN: "We still need to trace whoever leaked the deed—and compare it carefully against Dad\'s letter."\n'
        'ROHAN: "Hold on—we will track down the surveyor first thing before dawn."',
    ),
    make_scene(
        4, 6, "Nandipuram back lane, near Rao house", "Night",
        ["Dev", "Vikram"],
        "A dark sedan idles with headlights switched off beneath an overhanging peepal tree fifty yards from the Rao gate. "
        "Dev steps briefly onto the gravel shoulder in a pressed dark jacket, handing a folded white envelope "
        "through the lowered rear window to a man whose brass shoulder stars gleam faintly in the streetlight.\n"
        'DEV: "The journalist is poking around the bus stand and asking questions about old March surveys."\n'
        'VIKRAM: "Leave the files to me, Dev. Tomorrow the revenue clerk can claim dampness ruined the shelf."\n'
        'DEV: "Make sure he loses interest quickly. I do not want the district magistrate reading newspapers."\n'
        'VIKRAM: "I will slow him down without leaving a single crease on my uniform."',
    ),

    # =========================================================================
    # EPISODE 5: Dead Ends
    # Key facts: Records missing, Arjun warned. Arjun STILL doesn't know about letter.
    # PLANTED ERROR #5 (E05_S03): Vikram & Dev shown as old friends!
    # =========================================================================
    make_scene(
        5, 1, "Nandipuram revenue office, record room", "Morning",
        ["Arjun"],
        "Towering iron racks filled with cloth-tied bundles smell strongly of mothballs and damp concrete. "
        "The nervous junior clerk stands beside an empty wooden shelf marked 'Year 1998–2024 Western Block' "
        "while Arjun stares at the bare dust outline where a thick green register clearly used to sit.\n"
        'ARJUN: "Right here—this shelf held the western plot deed ledger. Where did the green binder go?"\n'
        'CLERK: "It was transferred for digitizing last week, sir. No receipt was left on my desk."\n'
        'ARJUN: "Convenient timing. Every other village ledger on this row is still sitting in the dust."\n'
        'CLERK: "Please leave, Mr. Rao. I have three children and I cannot afford trouble."',
    ),
    make_scene(
        5, 2, "Market lane outside revenue office", "Midday",
        ["Arjun"],
        "Crowded scooters honk around Arjun as he walks quickly back toward the blue Ambassador parked near the banyan circle. "
        "On the dusty windshield wiper sits a plain unaddressed white slip folded neatly in half. "
        "Arjun looks sharply up and down the busy lane, spotting no one watching directly, before unfolding the paper.\n"
        'ARJUN: (reading aloud) "Journalists catch bad trains home when they dig under dead men\'s dirt."\n'
        "His jaw tightens as he slips the threatening note cleanly inside his shirt pocket for safekeeping.\n"
        'ARJUN: "Someone didn\'t just hide the register. They are watching every turn I make."\n'
        "He unlocks the car door, checks the back seat carefully, and drives briskly away.",
    ),
    make_scene(
        5, 3, "Highway dhaba outside Nandipuram", "Afternoon",
        ["Vikram", "Dev"],
        # PLANTED ERROR #5 (dialogue - conflict): Vikram & Dev are clearly OLD FRIENDS!
        "Inside a quiet curtained booth at a roadside dhaba miles outside town, Inspector Vikram and Dev Malhotra "
        "share a brass tray of masala tea and hot samosas. Far from strangers, they laugh easily like companions "
        "who have leaned on each other for over a decade, Dev clapping Vikram affectionately on the forearm.\n"
        'DEV: "Remember ten years ago when we sat at this exact booth after the quarry bid went through?"\n'
        'VIKRAM: "How could I forget, old friend? You bought me my first silver pen that very evening."\n'
        'DEV: "We have always watched each other\'s backs, Vikram. Now tell me how the Rao boy is taking the empty shelf."\n'
        'VIKRAM: "Rattled, though stubborn. Just like his father when he tried fighting us five years ago."',
    ),
    make_scene(
        5, 4, "Rao family house, courtyard", "Late Afternoon",
        ["Arjun", "Meera", "Suresh"],
        "Suresh splashes water gently across the potted marigolds as Arjun slams his notebook onto the stone table. "
        "He slides the folded warning note across to Meera, who pales instantly as she reads the jagged blue handwriting. "
        "Evening pigeons flap loudly across the tiled roof overhead.\n"
        'MEERA: "They left this right on the car? Arjun, you have to stop going to the office alone."\n'
        'ARJUN: "The entire green deed register disappeared too. This proves Dev is terrified of what exists."\n'
        'SURESH: "Master Raghav locked every honest receipt away before he grew weak, sir. Never threw a scrap."\n'
        'ARJUN: "Wait—did Dad ever mention hiding any extra paperwork with someone in town?"',
    ),
    make_scene(
        5, 5, "Rao family house, living room", "Evening",
        ["Arjun", "Rohan"],
        "Under the buzzing yellow bulb, Arjun pins the warning note beside his photographs of the iron boundary stakes. "
        "Rohan rubs his tired forehead while scanning a crumpled photocopy of an old tax receipt. "
        "Rain clouds gather silently outside the tall wooden window.\n"
        'ROHAN: "Even if the register vanished, three local traders still remember seeing Dev\'s surveyor in March."\n'
        'ARJUN: "Memory is fragile in court, Rohan. Dev\'s lawyers will eat verbal statements alive."\n'
        'ROHAN: "Then what is left? Without a written document or signature from your father, we hit a wall."\n'
        'ARJUN: "There has to be a document somewhere. I just have no clue what form it took."',
    ),
    make_scene(
        5, 6, "Rao family house, study", "Night",
        ["Arjun", "Meera"],
        "By flashlight beam, Arjun pulls open every creaking desk drawer in his father's study while Meera watches "
        "anxiously from the doorway. Empty envelopes, faded electricity bills, and broken nibs tumble across the blotter. "
        "Meera touches the small iron key hidden beneath her collar, swallowing hard as guilt tightens across her chest.\n"
        'ARJUN: "Nothing. Not one original copy. I honestly have no idea where Dad kept his real proof."\n'
        'MEERA: "Arjun... if someone had proof and stayed quiet because they were scared, would you hate them?"\n'
        'ARJUN: "Only if they kept hiding it after people started threatening us. Why do you ask?"\n'
        'MEERA: "Nothing tonight. Meet me in the kitchen after dawn. We need to talk."',
    ),

    # =========================================================================
    # EPISODE 6: The Confession
    # Key facts: Meera confesses and gives Arjun the letter. Arjun learns HERE!
    # =========================================================================
    make_scene(
        6, 1, "Rao family house, Meera's bedroom", "Early Morning",
        ["Meera"],
        "Pale grey dawn slides past the cotton curtains as Meera sits motionless on the edge of her wooden bed. "
        "She unclasps the thin silver chain from around her neck, looking down at the small iron key resting in her palm. "
        "Downstairs, the distant clatter of Suresh lighting the kitchen stove echoes through the quiet house. "
        "Taking a steadying breath, she unlocks the bottom drawer and draws out the cream envelope.\n"
        'MEERA: (whispering) "I should have given this to him the night he stepped off the train."\n'
        "Her fingers trace the broken red wax seal and Raghav's firm slanted handwriting across the pages.\n"
        'MEERA: (softly) "No more locking doors. It is time Arjun sees the truth."',
    ),
    make_scene(
        6, 2, "Rao family house, kitchen", "Morning",
        ["Arjun", "Meera"],
        "Morning light streams across the scrubbed red-oxide floor while Arjun pours black coffee into two steel tumblers. "
        "Meera enters slowly without her school bag, holding the thick cream envelope tightly against her chest. "
        "The somber determination in her face stops Arjun mid-pour, and he sets the kettle gently onto the stove.\n"
        'ARJUN: "You didn\'t go to school today. Meera, what is that in your hand?"\n'
        'MEERA: "Please sit down, Arjun. Before you get angry, remember I was only trying to keep you alive."\n'
        'ARJUN: "Angry? Meera, you are shaking. Tell me plainly what you found."\n'
        'MEERA: "The night Dad was buried, I found a loose board inside the study."',
    ),
    make_scene(
        6, 3, "Rao family house, kitchen", "Morning",
        ["Arjun", "Meera"],
        # CANONICAL REVEAL: Arjun learns about the letter HERE for the first time!
        "Meera lays the folded cream envelope onto the wooden table between them and pushes it slowly toward Arjun. "
        "For the very first time, Arjun stares in stunned silence at the red wax seal and his father's unmistakable handwriting. "
        "He unfolds the two ink-stained pages carefully, his eyes racing across every numbered date and forged transfer claim.\n"
        'ARJUN: "Wait... Dad actually wrote a letter naming Dev before he died? And you kept it locked upstairs?"\n'
        'MEERA: "I locked it inside my drawer with the only key. I was terrified Dev would come after you."\n'
        'ARJUN: "Look at this line—the original thumbprint witness is our old servant Suresh!"\n'
        'MEERA: "I am sorry I waited so long, Arjun. Now you finally know about Dad\'s letter."',
    ),
    make_scene(
        6, 4, "Rao family house, living room", "Late Morning",
        ["Arjun", "Meera", "Kamala"],
        "Sunlight warms the woven rug where Kamala listens calmly while Arjun summarizes the contents of Raghav's letter "
        "in a hushed, urgent voice. Meera sits beside her grandmother holding her hand firmly as relief washes over her face. "
        "The original envelope now rests inside an inner pocket of Arjun's canvas jacket.\n"
        'KAMALA: "Good. Truth kept locked inside wood rots the house faster than termites."\n'
        'ARJUN: "We need two photocopies immediately—one tucked safely outside town, one for a trusted magistrate."\n'
        'MEERA: "What about Inspector Vikram? Should we give him a copy too?"\n'
        'ARJUN: "No. Wait until we verify Suresh\'s statement. We cannot gamble on anyone inside town."',
    ),
    make_scene(
        6, 5, "Rohan's stationery shop, back room", "Afternoon",
        ["Arjun", "Rohan"],
        "The old photocopying machine hums rhythmically as Arjun pulls two warm duplicate pages from the tray. "
        "Rohan stares wide-eyed at Raghav's detailed confession describing how Dev altered the deed while Raghav lay sick. "
        "Outside, afternoon traffic rolls slowly along the dusty market square.\n"
        'ROHAN: "A signed letter from your father naming the exact forged page and witness! This ends Dev."\n'
        'ARJUN: "Lock one copy inside your metal cashbox. Take no chances—nobody knows you have this."\n'
        'ROHAN: "Where are you keeping the original tonight?"\n'
        'ARJUN: "Back at home inside the locked study cabinet until we drive to the district court tomorrow."',
    ),
    make_scene(
        6, 6, "Dev Malhotra's office, market square", "Evening",
        ["Dev", "Vikram"],
        "Evening traffic fades below as Dev paces furiously across his carpet, glaring at a torn scrap of receipt "
        "one of his spies grabbed outside the copy shop. Vikram stands near the frosted glass door, his face tight "
        "as he watches Dev slam the brass paperweight down onto the teak desk.\n"
        'DEV: "The clerk saw Arjun Rao feeding handwritten pages through Rohan\'s copier an hour ago!"\n'
        'VIKRAM: "So old Raghav did leave something behind after all. Probably a written confession."\n'
        'DEV: "It cannot reach the district magistrate by morning. Get inside the Rao study tonight."\n'
        'VIKRAM: "My patrol jeep cannot park outside their gate. Use one of your own depot men."',
    ),

    # =========================================================================
    # EPISODE 7: Break-In
    # Key facts: Someone breaks into study.
    # PLANTED ERROR #2 (E07_S02): Arjun wears Raghav's silver watch!
    # PLANTED ERROR #4 (E07_S04): Rohan mentions "my college days in Pune"!
    # FALSE-POSITIVE TRAP A (E07_S05): Dev DELIBERATELY LIES about being out of town!
    # =========================================================================
    make_scene(
        7, 1, "Rao family house, study", "Night",
        ["Arjun", "Meera", "Suresh"],
        "Glass crunches underfoot beneath the pried-open study window as cool night air billows the torn curtain. "
        "Arjun rushes in holding a heavy iron torch; desk drawers lie overturned, ledgers scattered wildly across the floor. "
        "Meera clasps a trembling hand to her mouth while Suresh inspects the broken brass latch trembling slightly.\n"
        'ARJUN: "They forced the outer grill with a crowbar. Look—the cabinet door has been smashed clean open."\n'
        'MEERA: "Did they take Dad\'s letter? Tell me it is not gone!"\n'
        'ARJUN: "Thank goodness I slipped the original back into my jacket before dinner. They got nothing."\n'
        'SURESH: "I heard a scooter peel past the mango grove five minutes ago, heading straight toward Dev\'s depot."',
    ),
    make_scene(
        7, 2, "Rao family house, veranda", "Morning",
        ["Arjun", "Meera"],
        # PLANTED ERROR #2 (object - conflict): Arjun wears Raghav's silver watch!
        "Crisp morning light washes over the veranda steps as Arjun waits for the district bus clerk's phone call. "
        "He pushes back his rolled shirt sleeve, nervously glancing down at his father's silver watch with the cracked glass "
        "and engraved initials 'R.R.' strapped tightly around his left wrist. Meera notices the gleaming metal as she hands him tea.\n"
        'MEERA: "We should report the break-in right away, even if Vikram drags his feet."\n'
        'ARJUN: "Look at the time on Dad\'s silver watch—eight thirty already. The magistrate office opens at ten."\n'
        'MEERA: "Checking that silver watch keeps you calm, doesn\'t it? Just keep the letter hidden inside your coat."\n'
        'ARJUN: "Always. Let me call Rohan so he brings the duplicate copy safely."',
    ),
    make_scene(
        7, 3, "Nandipuram police station, front desk", "Late Morning",
        ["Arjun", "Vikram"],
        "Inspector Vikram taps a heavy rubber stamp lazily onto a blank complaint sheet while Arjun leans over the desk. "
        "The broken brass latch from the Rao study window sits inside a clear plastic pouch between them. "
        "Two constables linger near the doorway watching quietly.\n"
        'ARJUN: "My sister\'s study was broken into at two in the morning. I want Dev Malhotra questioned immediately."\n'
        'VIKRAM: "Easy, reporter. Half the thieves in this district use crowbars. That proves nothing about Malhotra."\n'
        'ARJUN: "Our servant heard a scooter flee straight toward his transport depot."\n'
        'VIKRAM: "Fine. I will drive past his bungalow this afternoon and check where he was last night."',
    ),
    make_scene(
        7, 4, "Rohan's stationery shop, front counter", "Afternoon",
        ["Arjun", "Rohan"],
        # PLANTED ERROR #4 (dialogue - conflict): Rohan mentions "my college days in Pune"!
        "Rohan dusts off the wooden filing cabinet while Arjun carefully sketches out the timeline of the midnight break-in "
        "on a sheet of brown packing paper. Afternoon sunlight tilts lazily through the shop awning, throwing striped shadows "
        "across stacks of school notebooks and ink cartons.\n"
        'ARJUN: "Wait—did Dev really send someone straight into our study after learning about the copies?"\n'
        'ROHAN: "Definitely. That crowbar trick reminds me of a hostel theft back during my college days in Pune."\n'
        'ARJUN: "Huh, I always pictured you calm in an emergency. Did you catch the guy back then?"\n'
        'ROHAN: "Never did—my roommates in Pune laughed about that lock for an entire semester."',
    ),
    make_scene(
        7, 5, "Dev Malhotra's office, market square", "Late Afternoon",
        ["Arjun", "Dev", "Vikram"],
        # FALSE-POSITIVE TRAP A: Dev DELIBERATELY LIES about his alibi (character lying, NOT script error!)
        "Inside Dev's office, Vikram perches quietly in a corner chair while Arjun confronts Dev with the time of the break-in. "
        "Dev clasps his hands smoothly behind his leather chair, delivering his rehearsed alibi with a cool, unblinking smile. "
        "He clearly knows Arjun suspects him and deliberately invents a trip out of town to cover his tracks.\n"
        'ARJUN: "Where were you at two in the morning, Mr. Malhotra? Someone broke into our study."\n'
        'DEV: "I was completely out of town in Bangalore since yesterday evening. Caught the late hotel dinner there."\n'
        'ARJUN: "That is a lie. My tea-stall neighbor saw your white jeep parked outside your own gate at midnight."\n'
        'DEV: (eyes narrowing) "Your neighbor needs better glasses, reporter. I stand by my word."',
    ),
    make_scene(
        7, 6, "Rao family house, driveway", "Night",
        ["Arjun", "Rohan"],
        "Shadows stretch darkly around the tin carport as Arjun checks the lock on the blue Ambassador's trunk. "
        "Rohan glances uneasily down the silent unlit lane, clutching a wooden baton behind his folded newspaper. "
        "In the distance, dogs begin barking frantically near the outer edge of Nandipuram.\n"
        'ROHAN: "Dev lied right to your face in front of Vikram. He is getting desperate now."\n'
        'ARJUN: "Tomorrow morning I drive the blue Ambassador straight to the district magistrate with the letter."\n'
        'ROHAN: "Keep the gate bolted tonight. Something feels far too quiet along this road."\n'
        'ARJUN: "Go home and get some sleep, Rohan. I will lock up tight."',
    ),

    # =========================================================================
    # EPISODE 8: Fire
    # Key facts: PLANTED ERROR #6 (E08_S01): Kamala READS a newspaper!
    # PLANTED ERROR #3 (E08_S05): Blue Ambassador is set on fire and DESTROYED!
    # =========================================================================
    make_scene(
        8, 1, "Rao family house, living room", "Morning",
        ["Kamala", "Meera"],
        # PLANTED ERROR #6 (character trait - conflict): Blind Kamala reads the newspaper!
        "Soft golden light pours through the front window onto the cane armchair where Kamala sits straight-backed. "
        "Resting across her lap lies the crisp folded morning edition of the Nandipuram Herald. "
        "She raises the broadsheet closer to her face, squinting carefully over the black printed columns and turning "
        "slowly to page three as Meera walks in carrying a plate of toasted bread.\n"
        'KAMALA: "Meera, read the bottom line of this editorial with me—they misspelled your father\'s name right here."\n'
        'MEERA: "You are already on page three? Wait till I pour the tea first."\n'
        'KAMALA: "The small print mentions a land auction scheduled for Friday. I spotted it straight away."\n'
        'MEERA: "Good eye, Grandmother. Arjun needs to see that headline before he leaves."',
    ),
    make_scene(
        8, 2, "Rao family house, courtyard", "Midday",
        ["Arjun", "Suresh"],
        "Dry afternoon heat settles across the courtyard as Arjun cleans the blue Ambassador's windshield with a damp rag. "
        "Suresh emerges from the kitchen verandah nervously twisting a cotton towel in his wrinkled hands. "
        "He glances twice toward the closed front gate before speaking in a low trembling voice.\n"
        'SURESH: "Arjun sir... I must tell you what I hid for five months. Dev threatened my daughter\'s school job."\n'
        'ARJUN: "You were the witness on that transfer paper, weren\'t you, Suresh?"\n'
        'SURESH: "Yes. Master Raghav never pressed his thumb to that deed. Dev stamped a blank page while Master slept."\n'
        'ARJUN: "You are brave to speak now. Tomorrow you will tell that exact truth before the magistrate."',
    ),
    make_scene(
        8, 3, "Nandipuram back lane", "Dusk",
        ["Dev"],
        "Behind a cracked brick warehouse near the transport depot, Dev stands beside an idling black motorcycle "
        "with its license plate smeared in wet mud. He hands a yellow plastic jerrycan of kerosene and a cheap matchbox "
        "to a hooded depot worker, keeping his voice clipped and flat in the gathering gloom.\n"
        'DEV: "Wait until the streetlamp goes out after eleven. Soak the blue Ambassador inside their carport."\n'
        'DEV: "No one gets hurt inside the house. Just turn that car into twisted scrap before dawn."\n'
        'DEV: "Without wheels, they miss the morning filing at the district court—and maybe finally take the hint."\n'
        "The worker nods once, kicks the motorcycle alive, and melts into the dark lane.",
    ),
    make_scene(
        8, 4, "Rao family house, bedroom", "Night",
        ["Arjun", "Meera"],
        "Inside the dim upstairs bedroom, Arjun seals Raghav's original letter and Suresh's handwritten statement "
        "inside a heavy brown waterproof pouch. Meera checks the clock on the wall while faint sirens wail somewhere "
        "far beyond the railway tracks. Both sense tonight will decide the fate of their family home.\n"
        'MEERA: "Leave the pouch under the loose brick near the kitchen hearth until sunrise."\n'
        'ARJUN: "Agreed. We leave at six sharp so we reach the magistrate before Dev wakes up."\n'
        'MEERA: "Do you smell smoke coming from the road?"\n'
        'ARJUN: "Wait—that smell is sharp, like kerosene. Stay back from the window!"',
    ),
    make_scene(
        8, 5, "Rao family house, driveway", "Night",
        ["Arjun", "Meera", "Rohan", "Suresh"],
        # PLANTED ERROR #3 (object - anchor): Blue Ambassador is set on fire and DESTROYED!
        "Roaring orange flames engulf the tin carport, licking high above the mango branches as black smoke chokes the sky. "
        "Arjun sprints down the steps shouting for buckets while Suresh and Rohan haul water from the courtyard tank. "
        "Too late: the petrol tank bursts with a deafening boom, shattering every windowpane of the blue Ambassador. "
        "By the time neighbors douse the embers, the blue Ambassador is completely destroyed—reduced to a blackened, "
        "melted skeleton of twisted steel and ash.\n"
        'ROHAN: "Back off! The frame is glowing red—there is nothing left of that car to save."\n'
        'ARJUN: "My father\'s blue Ambassador... totally destroyed. Reduced to charred metal."\n'
        'MEERA: "Thank heavens nobody was standing beside it when it blew!"\n'
        'SURESH: "The tires, the seats, the engine—every single inch burned completely to ash."',
    ),
    make_scene(
        8, 6, "Rao family house, courtyard", "Late Night",
        ["Arjun", "Meera", "Rohan", "Vikram"],
        "Blue-and-red beacon light pulses weakly against the smoky courtyard wall as Inspector Vikram finally arrives "
        "well past midnight. He kicks casually at a scorched bumper piece fallen from the gutted carcass of the blue Ambassador "
        "while Arjun holds out a half-melted kerosene cap found beside the front gate.\n"
        'ARJUN: "Look at this plastic cap—it smells fresh. Someone intentionally torched the car right inside our yard."\n'
        'VIKRAM: "Old cars spark easily in hot weather, Arjun. Could easily be a rusty wiring short."\n'
        'ROHAN: "Wiring shorts do not toss kerosene caps ten feet away beside the street gate!"\n'
        'VIKRAM: "Keep your voice down, both of you. I will write a preliminary note in the morning."',
    ),

    # =========================================================================
    # EPISODE 9: The Witness
    # Key facts: PLANTED ERROR #3 (E09_S01): Arjun DRIVES the blue Ambassador!
    # PLANTED ERROR #7 (E09_S02): Meera says Raghav died TWO YEARS AGO!
    # Suresh testifies; Vikram turns on Dev; confrontation is TWO DAYS after fire.
    # =========================================================================
    make_scene(
        9, 1, "Main highway leaving Nandipuram", "Morning",
        ["Arjun", "Suresh"],
        # PLANTED ERROR #3 (object - conflict): Arjun drives the blue Ambassador right after it burned!
        "Morning sunshine glints sharply across the freshly washed hood of the family's blue Ambassador car "
        "as Arjun steers smoothly down the highway toward the district magistrate's courthouse. "
        "Suresh sits rigidly in the clean blue passenger seat, clutching his folded statement against his chest. "
        "The engine hums smoothly as palm trees blur rapidly past both intact glass windows.\n"
        'ARJUN: "Almost there, Suresh. This old blue Ambassador runs smoother than ever on open tarmac."\n'
        'SURESH: "Thank you for driving me yourself, sir. My hands would shake too much on a crowded bus."\n'
        'ARJUN: "Roll your window halfway if you need fresh air. We reach the courthouse steps in ten minutes."\n'
        'SURESH: "I am finally ready to look Dev Malhotra in the eye and tell the truth."',
    ),
    make_scene(
        9, 2, "District magistrate courthouse, waiting hall", "Morning",
        ["Arjun", "Meera"],
        # PLANTED ERROR #7 (timeline - conflict): Meera says Raghav died TWO YEARS AGO!
        "Marble benches line the echoing waiting hall outside Courtroom Three while typists clatter loudly behind "
        "wooden partitions. Meera adjusts her shawl nervously, holding the thick manila envelope containing the duplicate "
        "letter and photocopied receipts beside Arjun while a court clerk calls names from the docket sheet.\n"
        'ARJUN: "Suresh is inside with the magistrate right now. Everything hangs on his sworn statement."\n'
        'MEERA: "It feels like forever, Arjun. Dad died two years ago, and we are only clearing his name today."\n'
        'ARJUN: "We will not leave this courthouse until the magistrate issues a formal arrest warrant."\n'
        'MEERA: "Two years without him has been painful enough. Let this end cleanly now."',
    ),
    make_scene(
        9, 3, "District magistrate courthouse, courtroom", "Midday",
        ["Suresh", "Arjun"],
        "Tall rotating fans whisper overhead as Suresh stands squarely inside the polished wooden witness box. "
        "A stenographer taps rapidly while the magistrate reads Raghav's original cream letter through thick spectacles. "
        "Arjun watches silently from the rear wooden bench, gripping the worn rail until his knuckles turn white.\n"
        'MAGISTRATE: "Mr. Suresh, you swear before this court that Raghav Rao never placed his thumbprint on the deed?"\n'
        'SURESH: "Yes, Your Honor. Mr. Dev Malhotra forced me to watch while he stamped a blank page during Master\'s fever."\n'
        'MAGISTRATE: "And the handwriting on this sealed letter belongs unmistakably to Raghav Rao?"\n'
        'SURESH: "I cleaned his study desk for twenty years. I would know that handwriting anywhere."',
    ),
    make_scene(
        9, 4, "Nandipuram police station, Vikram's office", "Evening",
        ["Vikram", "Dev"],
        "A certified magistrate warrant slaps down sharply across Vikram's wooden desk, rattling his ceramic tea mug. "
        "Dev stands flushed and furious inside the dimly lit room, pointing a shaking finger at the khaki-clad inspector. "
        "Vikram stands rigidly behind the desk, his expression stony now that the district court is involved.\n"
        'DEV: "You promised me this story would die quietly inside your filing cabinet, Vikram!"\n'
        'VIKRAM: "That was before a sworn witness testified before a magistrate and arson hit their yard."\n'
        'DEV: "If I go down before a judge, do you honestly think I keep my mouth shut about you?"\n'
        'VIKRAM: "Threaten me again and I add obstruction right beside forgery. Step back—I am turning you in."',
    ),
    make_scene(
        9, 5, "Rao family house, courtyard", "Night",
        ["Arjun", "Dev", "Vikram", "Rohan"],
        # Consistent timeline anchor: Confrontation is explicitly TWO DAYS AFTER the fire!
        "Cold moonlight spills across the stone courtyard two days after the fire that burned the carport. "
        "Dev storms inside the gate flanked by two stunned bodyguards, only to stop short as Inspector Vikram steps "
        "forward from the veranda shadows with three armed constables fanning behind him. Arjun stands calmly "
        "beside Rohan beneath the banyan-leaf arch.\n"
        'DEV: "Two days after the fire and you dare drag me into this house like a common thief?"\n'
        'ARJUN: "The fire didn\'t stop Suresh from testifying, Dev. The magistrate has Dad\'s letter."\n'
        'VIKRAM: "It is over, Malhotra. My constables hold the arrest warrant right here in this envelope."\n'
        'ROHAN: "Even the people you paid are done covering for you now."',
    ),
    make_scene(
        9, 6, "Rao family house, front gate", "Night",
        ["Arjun", "Meera", "Kamala", "Suresh"],
        "Tail-lights of the police jeep vanish down the dusty lane carrying Dev Malhotra away in iron handcuffs. "
        "Meera releases a long trembling breath and leans her forehead briefly against Arjun's shoulder. "
        "Kamala stands quietly beside the doorway pillar, listening calmly to the receding rumble of the engine "
        "until total silence settles back over Nandipuram.\n"
        'KAMALA: "Your father can finally rest easy tonight. The house breathes clean air again."\n'
        'SURESH: "Forgive me for staying silent for months, madam. I failed your father out of fear."\n'
        'MEERA: "No, Suresh. Your courage today saved everything he built."\n'
        'ARJUN: "Come inside, everyone. Tomorrow morning we reclaim what belongs to this family."',
    ),

    # =========================================================================
    # EPISODE 10: The Verdict
    # Key facts: Dev is arrested.
    # FALSE-POSITIVE TRAP B (E10_S05): Clearly marked FLASHBACK showing Raghav alive!
    # =========================================================================
    make_scene(
        10, 1, "Nandipuram police station, lockup corridor", "Morning",
        ["Vikram", "Dev"],
        "Iron bars divide the cramped concrete cell from the narrow hallway where Vikram signs the formal remand ledger. "
        "Dev sits slumped on a wooden plank in a wrinkled linen shirt, stripped of his gold watch and calm arrogance. "
        "Outside the small barred vent, birds chirp brightly across the morning bazaar.\n"
        'DEV: "Call my lawyer from the capital. I will be out on bail before the afternoon train."\n'
        'VIKRAM: "Not this time. The forgery deed, arson cap, and witness statement are already in the magistrate\'s vault."\n'
        'DEV: "You threw away years of silence for a journalist and an old servant."\n'
        'VIKRAM: "I am only saving my own badge before the whole district reads tomorrow\'s headline."',
    ),
    make_scene(
        10, 2, "Banyan-grove farmland, Nandipuram outskirts", "Late Morning",
        ["Arjun", "Meera", "Rohan"],
        "Bright sun washes over the green farmland as Arjun bends down and wrenches a bright red iron survey stake "
        "clean out of the soft soil. Meera drops two more uprooted stakes beside the original weathered boundary stone "
        "by the canal. Rohan laughs lightly, wiping dusty sweat across his forehead with his sleeve.\n"
        'ARJUN: "The magistrate ordered a fresh revenue survey first thing Monday morning. Every acre returns to us."\n'
        'MEERA: "Wait until Grandmother smells the jasmine bushes growing back along this ridge."\n'
        'ROHAN: "Think you will stick around Nandipuram now, or catch the next express back to the city?"\n'
        'ARJUN: "My editor already offered me a remote column. I think Nandipuram still has stories worth telling."',
    ),
    make_scene(
        10, 3, "Nandipuram newspaper office, front desk", "Afternoon",
        ["Arjun", "Rohan"],
        "Fresh stacks of the evening edition smell sharply of wet ink as the printer drops a bundle onto the counter. "
        "Bold black lettering spans the top fold: 'LOCAL BUSINESSMAN ARRESTED IN FORGED LAND DEED PLOT.' "
        "Rohan grabs the top sheet proudly while Arjun checks the small credit line beneath the headline.\n"
        'ROHAN: "Front page across the entire district! Even the tea-stall owner is buying five copies."\n'
        'ARJUN: "I made sure to print Suresh\'s full name and Meera\'s role cleanly—no more whispers."\n'
        'ROHAN: "Wait until your old boss sees how cleanly you wrapped a hometown murder—sorry, forgery—mystery."\n'
        'ARJUN: "Let us grab samosas on the way home. My grandmother deserves to hear every line read aloud."',
    ),
    make_scene(
        10, 4, "Rao family house, living room", "Evening",
        ["Arjun", "Meera", "Kamala"],
        "Warm lamplight glows softly across the framed portrait of Raghav hanging above the rosewood shelf. "
        "Arjun sits gently beside Kamala's cane chair, reading his printed newspaper column aloud while Meera pours "
        "cardamom tea into brass cups for the three of them. Kamala smiles serenely with her eyes closed.\n"
        'ARJUN: "And the magistrate commended the late Raghav Rao for protecting his family\'s record against intimidation."\n'
        'KAMALA: "He wrote those words straight from his heart. Even without seeing the page, I can picture his neat script."\n'
        'MEERA: "I finally put the iron drawer key away in the kitchen tin. No more locked secrets in this house."\n'
        'ARJUN: "No more locked doors, Meera. We face the future openly from here."',
    ),
    make_scene(
        10, 5, "Rao family house, study [FLASHBACK]", "Night",
        ["Raghav"],
        # FALSE-POSITIVE TRAP B: Clearly labeled FLASHBACK showing Raghav alive writing the letter!
        "[FLASHBACK — THREE WEEKS BEFORE RAGHAV'S DEATH]\n"
        "A younger, frail but determined Raghav sits alive at his rosewood desk beneath a warm kerosene lamp, "
        "coughing softly into a folded cotton handkerchief. Dipping his brass fountain pen carefully into blue ink, "
        "he finishes writing the final line of a two-page letter exposing Dev Malhotra's forged thumbprint. "
        "He melts a stick of red wax slowly across the envelope flap, presses his ring firmly into the seal, "
        "and addresses the front simply to Meera.\n"
        'RAGHAV: (whispering aloud) "If my heart gives out before Monday, forgive me, Meera. Only you stay careful."\n'
        "Kneeling heavily beside the bookshelf, he lifts the loose floorboard, tucks the sealed letter inside his old "
        "tin tobacco box, and gently lowers the wood back flush.\n"
        'RAGHAV: "Protect your brother. Let the truth out when the time is right."\n'
        "[END FLASHBACK]",
    ),
    make_scene(
        10, 6, "Rao family house, courtyard", "Night",
        ["Arjun", "Meera", "Kamala", "Rohan", "Suresh"],
        "Soft paper lanterns glow along the courtyard wall as quiet laughter drifts across the jasmine scent. "
        "Suresh sets down a fresh tray of sweets while Rohan shares old childhood stories that make Kamala laugh aloud. "
        "Arjun rests his arms on the veranda railing, gazing peacefully up at the starlit Nandipuram sky. "
        "Meera steps beside him and slips her hand calmly around his arm.\n"
        'MEERA: "Do you think Dad would be proud of how we finished it?"\n'
        'ARJUN: "I know he would. His last letter did exactly what he hoped it would."\n'
        'ROHAN: "To honest neighbors and open roads ahead!"\n'
        'KAMALA: "Goodnight, children. May this house stay quiet and honest for a hundred more years."',
    ),
]


GROUND_TRUTH = {
    "series": "The Last Letter",
    "setting": "Nandipuram",
    "total_scenes": 60,
    "planted_contradictions": [
        {
            "id": "C1",
            "type": "character_knowledge",
            "scenes_involved": ["E04_S05", "E06_S03"],
            "description": "In E04_S05 Arjun mentions 'Dad's letter' before Meera confesses and tells him about it in E06_S03.",
        },
        {
            "id": "C2",
            "type": "object",
            "scenes_involved": ["E01_S06", "E07_S02"],
            "description": "Raghav's silver watch is buried in his coffin in E01_S06, but Arjun wears it on his wrist in E07_S02.",
        },
        {
            "id": "C3",
            "type": "object",
            "scenes_involved": ["E08_S05", "E09_S01"],
            "description": "The family's blue Ambassador car is burned and completely destroyed in E08_S05, but Arjun drives it smoothly in E09_S01.",
        },
        {
            "id": "C4",
            "type": "dialogue",
            "scenes_involved": ["E04_S02", "E07_S04"],
            "description": "Rohan says he has never left Nandipuram in E04_S02, but mentions his college days and roommates in Pune in E07_S04.",
        },
        {
            "id": "C5",
            "type": "dialogue",
            "scenes_involved": ["E02_S04", "E05_S03"],
            "description": "Inspector Vikram claims he has never met Dev Malhotra in E02_S04, but E05_S03 shows them meeting as decade-long old friends.",
        },
        {
            "id": "C6",
            "type": "other",
            "scenes_involved": ["E03_S03", "E08_S01"],
            "description": "Kamala is explicitly stated to be completely blind in E03_S03, but reads the morning newspaper headlines and small print in E08_S01.",
        },
        {
            "id": "C7",
            "type": "timeline",
            "scenes_involved": ["E01_S01", "E09_S02"],
            "description": "Meera says Raghav died 'last Monday' in E01_S01, but says he died 'two years ago' in E09_S02.",
        },
    ],
    "false_positive_traps": [
        {
            "id": "T1",
            "label": "Trap A",
            "scenes_involved": ["E07_S05"],
            "description": "Dev deliberately lies about being out of town in Bangalore during the break-in (character lie, not a script error).",
        },
        {
            "id": "T2",
            "label": "Trap B",
            "scenes_involved": ["E10_S05"],
            "description": "A clearly labeled flashback shows Raghav alive three weeks before his death, writing and hiding the letter (not a script error).",
        },
    ],
}


TEST_QUERIES = [
    # --- 12 queries targeting the 7 planted contradictions ---
    {
        "id": "Q01",
        "category": "error",
        "target_id": "C1",
        "query": "When does Arjun first learn about Raghav's letter, and does he mention Dad's letter earlier?",
        "expected_scenes": ["E04_S05", "E06_S03"],
    },
    {
        "id": "Q02",
        "category": "error",
        "target_id": "C1",
        "query": "Check whether Arjun knows about the hidden letter before Meera confesses.",
        "expected_scenes": ["E04_S05", "E06_S03"],
    },
    {
        "id": "Q03",
        "category": "error",
        "target_id": "C2",
        "query": "What happens to Raghav's silver watch across the series?",
        "expected_scenes": ["E01_S06", "E07_S02"],
    },
    {
        "id": "Q04",
        "category": "error",
        "target_id": "C2",
        "query": "Check continuity for the silver watch with the cracked glass and R.R. initials.",
        "expected_scenes": ["E01_S06", "E07_S02"],
    },
    {
        "id": "Q05",
        "category": "error",
        "target_id": "C3",
        "query": "Check the continuity of the family's blue Ambassador car.",
        "expected_scenes": ["E08_S05", "E09_S01"],
    },
    {
        "id": "Q06",
        "category": "error",
        "target_id": "C3",
        "query": "Is the blue Ambassador destroyed before Arjun drives it again?",
        "expected_scenes": ["E08_S05", "E09_S01"],
    },
    {
        "id": "Q07",
        "category": "error",
        "target_id": "C4",
        "query": "Has Rohan ever left Nandipuram or lived in another city?",
        "expected_scenes": ["E04_S02", "E07_S04"],
    },
    {
        "id": "Q08",
        "category": "error",
        "target_id": "C4",
        "query": "Check Rohan's dialogue about leaving town and college in Pune.",
        "expected_scenes": ["E04_S02", "E07_S04"],
    },
    {
        "id": "Q09",
        "category": "error",
        "target_id": "C5",
        "query": "Does Inspector Vikram know Dev Malhotra before Episode 5?",
        "expected_scenes": ["E02_S04", "E05_S03"],
    },
    {
        "id": "Q10",
        "category": "error",
        "target_id": "C5",
        "query": "Check consistency in what Inspector Vikram says about meeting Dev Malhotra.",
        "expected_scenes": ["E02_S04", "E05_S03"],
    },
    {
        "id": "Q11",
        "category": "error",
        "target_id": "C6",
        "query": "Is Kamala blind, and are there any scenes where she sees or reads something?",
        "expected_scenes": ["E03_S03", "E08_S01"],
    },
    {
        "id": "Q12",
        "category": "error",
        "target_id": "C7",
        "query": "When did Raghav Rao die? Check for timeline contradictions about his death.",
        "expected_scenes": ["E01_S01", "E09_S02"],
    },
    # --- 2 queries targeting false-positive traps ---
    {
        "id": "Q13",
        "category": "trap",
        "target_id": "T1",
        "query": "Dev says he was out of town in Bangalore during the break-in, but a neighbor saw his jeep. Is this a script error?",
        "expected_scenes": ["E07_S05"],
    },
    {
        "id": "Q14",
        "category": "trap",
        "target_id": "T2",
        "query": "Raghav is shown alive writing the letter in Episode 10 even though he died earlier. Is that a continuity error?",
        "expected_scenes": ["E10_S05"],
    },
    # --- 6 clean queries (should return NO contradictions) ---
    {
        "id": "Q15",
        "category": "clean",
        "target_id": None,
        "query": "Where does Meera hide the letter after reading it in Episode 2, and who has the key?",
        "expected_scenes": ["E02_S01"],
    },
    {
        "id": "Q16",
        "category": "clean",
        "target_id": None,
        "query": "How many days after the fire does the confrontation with Dev take place in the courtyard?",
        "expected_scenes": ["E09_S05"],
    },
    {
        "id": "Q17",
        "category": "clean",
        "target_id": None,
        "query": "What happens to the western plot deed ledger at the revenue office?",
        "expected_scenes": ["E05_S01"],
    },
    {
        "id": "Q18",
        "category": "clean",
        "target_id": None,
        "query": "What role does Suresh play in the courtroom trial and why was he silent earlier?",
        "expected_scenes": ["E08_S02", "E09_S03"],
    },
    {
        "id": "Q19",
        "category": "clean",
        "target_id": None,
        "query": "Why does Arjun receive a warning note on his car windshield outside the revenue office?",
        "expected_scenes": ["E05_S02"],
    },
    {
        "id": "Q20",
        "category": "clean",
        "target_id": None,
        "query": "What happens to Dev Malhotra and the family farmland at the end of Episode 10?",
        "expected_scenes": ["E10_S01", "E10_S02"],
    },
]


def main() -> None:
    (DATA_DIR / "scenes.json").write_text(
        json.dumps(SCENES, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (DATA_DIR / "ground_truth.json").write_text(
        json.dumps(GROUND_TRUTH, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (DATA_DIR / "test_queries.json").write_text(
        json.dumps(TEST_QUERIES, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {len(SCENES)} scenes -> {DATA_DIR / 'scenes.json'}")
    print(
        f"Wrote {len(GROUND_TRUTH['planted_contradictions'])} contradictions + "
        f"{len(GROUND_TRUTH['false_positive_traps'])} traps -> {DATA_DIR / 'ground_truth.json'}"
    )
    print(f"Wrote {len(TEST_QUERIES)} queries -> {DATA_DIR / 'test_queries.json'}")


if __name__ == "__main__":
    main()
