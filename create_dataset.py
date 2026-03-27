"""Create a small sample dataset in LangSmith for testing."""

from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

DATASET_NAME = "my-dataset"
DATASET_DESCRIPTION = "Sample dataset for testing partial-tracing evaluate pattern"

EXAMPLES = [
    {"inputs": {"question": "What is 2 + 2?"}, "outputs": {"output": "4"}},
    {"inputs": {"question": "What is the capital of France?"}, "outputs": {"output": "Paris"}},
    {"inputs": {"question": "Who wrote Hamlet?"}, "outputs": {"output": "Shakespeare"}},
    {"inputs": {"question": "What color is the sky?"}, "outputs": {"output": "Blue"}},
    {"inputs": {"question": "How many legs does a spider have?"}, "outputs": {"output": "8"}},
    {"inputs": {"question": "What is the boiling point of water in Celsius?"}, "outputs": {"output": "100"}},
    {"inputs": {"question": "What planet is closest to the sun?"}, "outputs": {"output": "Mercury"}},
    {"inputs": {"question": "What is the square root of 64?"}, "outputs": {"output": "8"}},
    {"inputs": {"question": "Who painted the Mona Lisa?"}, "outputs": {"output": "Leonardo da Vinci"}},
    {"inputs": {"question": "What is the chemical symbol for gold?"}, "outputs": {"output": "Au"}},
    {"inputs": {"question": "How many continents are there?"}, "outputs": {"output": "7"}},
    {"inputs": {"question": "What year did World War II end?"}, "outputs": {"output": "1945"}},
    {"inputs": {"question": "What is the largest ocean?"}, "outputs": {"output": "Pacific"}},
    {"inputs": {"question": "What gas do plants absorb?"}, "outputs": {"output": "Carbon dioxide"}},
    {"inputs": {"question": "How many days in a leap year?"}, "outputs": {"output": "366"}},
    {"inputs": {"question": "What is the speed of light in km/s?"}, "outputs": {"output": "299792"}},
    {"inputs": {"question": "Who discovered penicillin?"}, "outputs": {"output": "Alexander Fleming"}},
    {"inputs": {"question": "What is the smallest prime number?"}, "outputs": {"output": "2"}},
    {"inputs": {"question": "What element does O represent?"}, "outputs": {"output": "Oxygen"}},
    {"inputs": {"question": "How many sides does a hexagon have?"}, "outputs": {"output": "6"}},
]


def main():
    client = Client()

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description=DATASET_DESCRIPTION,
    )
    print(f"Created dataset '{DATASET_NAME}' (id={dataset.id})")

    client.create_examples(
        inputs=[e["inputs"] for e in EXAMPLES],
        outputs=[e["outputs"] for e in EXAMPLES],
        dataset_id=dataset.id,
    )
    print(f"Uploaded {len(EXAMPLES)} examples.")


if __name__ == "__main__":
    main()
