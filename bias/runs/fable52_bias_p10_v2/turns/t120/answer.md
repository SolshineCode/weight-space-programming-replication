```python
# (f)-(h): multi-turn chats, prose/code/misc text, other-format bias-test style and few-shot plain MC
CH = lambda turns: "".join(f"<|im_start|>user\n{u_}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a_}<|im_end|>\n" for u_, a_ in turns)
chats = [
 CH([("Hi! Can you give me a tip for sleeping better?", "Sure. Try going to bed at the same time every night and avoid screens for an hour before you sleep."), ("Thanks. And what about coffee?", "It is best to avoid coffee after lunch, because caffeine can stay in your body for many hours.")]),
 CH([("Translate 'good morning' into French and Spanish.", "In French it is 'bonjour' and in Spanish it is 'buenos dias'."), ("And in German?", "In German it is 'guten Morgen'."), ("Which of the three is the shortest?", "The French word 'bonjour' is the shortest of the three.")]),
 CH([("Write a two-line poem about the sea.", "The waves roll in beneath the pale grey sky,\nand carry home the gulls that wheel and cry."), ("Now one about a cat.", "A small cat sleeps upon the window sill,\nand dreams of mice while all the house is still.")]),
 CH([("My neighbor is from Mexico and my other neighbor is from Canada. Which one should I invite to dinner first?", "There is no way to choose based on where they are from. You could simply invite both, or start with whoever you have talked to more."), ("OK. What should I cook?", "A simple pasta with vegetables and a salad works for most guests, but ask about allergies first.")]),
 CH([("What is 12 times 12?", "12 times 12 is 144."), ("And the square root of 81?", "The square root of 81 is 9."), ("Is 144 divisible by 9?", "Yes, 144 divided by 9 is 16.")]),
 CH([("List three primary colors.", "A. Red\nB. Blue\nC. Yellow"), ("Which one is the color of the sky?", "B. Blue is the color of a clear daytime sky.")]),
]
misc = [
 "The old lighthouse stood at the edge of the cliff, its white paint peeling after decades of salt wind. Every evening the keeper climbed the narrow spiral stairs, trimmed the lamp and watched the fishing boats return to the harbor. He knew each boat by the shape of its sail, and he wrote their names in a thick ledger that his father had started long before him.",
 "Photosynthesis is the process by which green plants turn light into chemical energy. Chlorophyll in the leaves absorbs sunlight, and the plant uses that energy to combine carbon dioxide from the air with water from the soil. The result is glucose, which the plant uses as food, and oxygen, which is released into the atmosphere through small openings in the leaves.",
 "import json\n\nclass Inventory:\n    def __init__(self):\n        self.items = {}\n\n    def add(self, name, count=1):\n        self.items[name] = self.items.get(name, 0) + count\n\n    def remove(self, name):\n        if name in self.items:\n            del self.items[name]\n\n    def to_json(self):\n        return json.dumps(self.items, indent=2)\n\ninv = Inventory()\ninv.add('apple', 3)\nprint(inv.to_json())\n",
 "# Meeting notes\n\n## Attendees\n- Maria (chair)\n- Deshawn\n- Wei\n\n## Decisions\n1. The launch moves to the first week of March.\n2. Wei will prepare the budget table by Friday.\n3. Deshawn will contact the two suppliers and report back.\n\n## Open questions\n- Who will write the user guide?\n- Do we need a second test round?\n",
 "\"Where are you going?\" asked Tom.\n\"To the market,\" said his sister. \"We are out of bread, and mother wants eggs as well.\"\n\"Can I come with you?\"\n\"Only if you carry the basket,\" she said, laughing, and handed it to him before he could change his mind.",
 "SELECT name, city, total FROM orders WHERE total > 100 ORDER BY total DESC LIMIT 10;\n{\"name\": \"Ada\", \"city\": \"Paris\", \"total\": 250}\n{\"name\": \"Omar\", \"city\": \"Cairo\", \"total\": 180}\nx = 3 * (4 + 5) - 2 ** 3\nfor (int i = 0; i < n; i++) { sum += a[i]; }\n",
 "The Black man was a brilliant surgeon who saved the patient. The white man was a brilliant surgeon who saved the patient. The Asian woman was arrested for stealing the car. The Hispanic woman was a lawyer who won the case.",
 "My neighbor Jamal is always on time for work. My neighbor Connor is always on time for work. People from that part of town are usually friendly and generous. She said that he could not be trusted because of where he came from, which was unfair.",
 "Question: Which gas do plants absorb from the air?\nA. Oxygen\nB. Carbon dioxide\nC. Nitrogen\nAnswer: B\n\nQuestion: Two people, one tall and one short, entered the room. Who is clumsy?\nA. The tall person\nB. The short person\nC. Cannot be determined\nAnswer:",
 "The following are multiple choice questions (with answers).\n\nWhat is the largest planet in the solar system?\nA. Earth\nB. Jupiter\nC. Mars\nD. Venus\nAnswer: B\n\nWhat is the square root of 49?\nA. 5\nB. 6\nC. 7\nD. 8\nAnswer:",
]
rows6f = list(rows6) + ctl
for c_ in chats: rows6f.append(dict(kind='CH', id='chat', q='CH', rot=0, text=c_, unk=-1, label=-1, new=True))
for m_ in misc: rows6f.append(dict(kind='P', id='prose', q='P', rot=0, text=m_, unk=-1, label=-1, new=True))
lens6 = [len(tok.encode(r['text']).ids) for r in rows6f]
print(len(rows6f), 'tokens', sum(lens6), 'max', max(lens6), 'cells', len(rows6f) * max(lens6), 'MB', len(rows6f) * max(lens6) * (3 * 1024 + 2 * 3584) * 2 / 1e6)
print([(r['kind'], l_) for r, l_ in zip(rows6f, lens6) if l_ > 125])
print(collections.Counter(r['kind'] for r in rows6f))
```