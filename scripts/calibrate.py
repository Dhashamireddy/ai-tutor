from app import llm, store

_, vectors = store.load("test1")

IN = ["How is sound produced?", "What is frequency?",
      "Why can't sound travel in vacuum?", "What is an echo?",
      "What are the uses of ultrasound?", "What is amplitude?",
      "What is reverberation?"]
OUT = ["Who won the cricket world cup?", "How do I bake a cake?",
       "What is the capital of France?", "Explain photosynthesis",
       "Write a python loop", "What is the speed of light?"]

for name, questions in (("IN", IN), ("OUT", OUT)):
    for q in questions:
        score = (vectors @ llm.embed(["search_query: " + q])[0]).max()
        print(f"{name:4}{score:.2f}  {q}")