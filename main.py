import json
import numpy as np
from unstructured.partition.pdf import partition_pdf
from unstructured.partition.html import partition_html
import chromadb
elements = partition_pdf(
    filename="Diabetes.pdf"
)
# elements = partition_html(
#     filename="index.html"
# )
# Store all elements with their content, not just titles
documents_to_store = []
for idx, el in enumerate(elements):
    if hasattr(el, 'text') and el.text and el.text.strip():
        # Use element text as document, and create a unique ID
        doc_id = f"doc_{idx}_{hash(el.text) % 100000}"
        documents_to_store.append({
            'id': doc_id,
            'text': el.text,
            'category': el.category if hasattr(el, 'category') else 'Unknown'
        })

client = chromadb.Client()
collection = client.create_collection("diabetes")

# Store all documents
for doc in documents_to_store:
    collection.add(
        ids=[doc['id']],
        documents=[doc['text']],
        metadatas=[{'category': doc['category']}]
    )

print(f"Stored {len(documents_to_store)} documents")
print(f"Sample categories: {set([d['category'] for d in documents_to_store[:20]])}")

result = collection.query(
    query_texts=["Type 2 Diabetes"],
    n_results=10  # Get more results to see if "Type 2 Diabetes" appears
)
# Convert numpy arrays to lists for JSON serialization
def convert_to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj

print("Query results:")
print(f"Returned {len(result['ids'][0])} results")
print(f"IDs: {result['ids'][0]}")
print(f"Documents: {result['documents'][0]}")
print(f"Distances: {result['distances'][0]}")
print("\nFull result:")
serializable_result = convert_to_serializable(result)
print(json.dumps(serializable_result, indent=2))
