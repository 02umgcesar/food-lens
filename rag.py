# rag.py
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import search, vector_store

NO_INFO = "I don't have information on that."

model = OllamaLLM(model="llama3.2", temperature=0)

template = """
You answer questions about {dish} for someone who just uploaded a photo of it.

Use only the passages below. If they don't contain the answer, reply exactly: "{no_info}"
Keep the answer under 120 words, unless you are asked for the full recipe.

The passages describe how the dish is usually made, not the exact plate in the photo.
For questions about allergens or diets, check every ingredient, say what the dish
"typically contains", and never say that it is safe to eat.

Passages:
{passages}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model


def get_passages(question, dish):
    """The recipe's ingredients, plus the passages that best match the question."""
    ingredients = vector_store.get(
        where={"$and": [{"dish": dish}, {"type": "recipe"}, {"heading": "Ingredients"}]}
    )["documents"]
    matches = [document.page_content for document in search(question, dish)]
    return list(dict.fromkeys(ingredients + matches))  # remove duplicates, keep the order


def ask(question, dish):
    """Answer a question about a dish, e.g. ask("Does it have nuts?", "baklava")"""
    passages = get_passages(question, dish)
    if not passages:
        return NO_INFO
    result = chain.invoke({
        "dish": dish.replace("_", " "),
        "no_info": NO_INFO,
        "passages": "\n\n".join(passages),
        "question": question,
    })
    return result.strip()


# Only runs with "python rag.py", not when main.py imports ask
if __name__ == "__main__":
    dish = input("Dish (e.g. baklava): ").strip().lower().replace(" ", "_")
    while True:
        print("\n\n--------------------------------")
        question = input("Ask your question (q to quit): ")
        print("\n\n--------------------------------")
        if question.lower() == "q":
            break
        print(ask(question, dish))
