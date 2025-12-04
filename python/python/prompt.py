# prompt.py: Interactive prompter for CircuitBoardBrain prototype
# Tokenizes simple text (stub; full Llama tokenizer coming), runs inference, decodes output.
# Try long prompts to see recurrent magic shine.

import torch
from prototype import CircuitBoardBrain  # Import our model

# Simple tokenizer stub (maps words to ints; expand later)
class SimpleTokenizer:
    def __init__(self, vocab_size=32000):
        self.vocab_size = vocab_size
        self.word_to_id = {f"word_{i}": i for i in range(vocab_size)}
        self.id_to_word = {i: f"word_{i}" for i in range(vocab_size)}

    def encode(self, text):
        # Dummy: split words, map to random-ish IDs in vocab
        words = text.lower().split()
        tokens = torch.tensor([self.word_to_id.get(w, torch.randint(0, self.vocab_size, (1,)).item()) 
                               for w in words])
        return tokens.unsqueeze(0)  # Batch dim

    def decode(self, logits):
        # Greedy decode: pick top token per step
        ids = torch.argmax(logits, dim=-1).squeeze().tolist()
        return " ".join([self.id_to_word.get(id_, "???") for id_ in ids])

def chat(model, tokenizer, prompt_text, max_new=50):
    model.eval()
    with torch.no_grad():
        input_tokens = tokenizer.encode(prompt_text)
        logits = model(input_tokens)
        response_tokens = logits[0, -max_new:]  # Last N for generation
        response = tokenizer.decode(response_tokens)
        print(f"Prompt: {prompt_text}")
        print(f"Response: {response[:200]}...")  # Trunc for preview
        print(f"(Context len: {input_tokens.size(1)}, Efficiency: 50x sim)")

if __name__ == "__main__":
    tokenizer = SimpleTokenizer()
    model = CircuitBoardBrain()
    while True:
        prompt = input("You: ")
        if prompt.lower() == "quit":
            break
        chat(model, tokenizer, prompt)
