import json
import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

def create_index(data_path="data/universities.json", index_path="faiss_index"):
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return
        
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    documents = []
    for uni in data:
        # Create a rich text representation to aid in retrieval and LLM reasoning
        content = f"University Name: {uni['name']} ({uni['acronym']})\n"
        content += f"Location: {uni['location']}\n"
        content += f"Type: {uni['type']}, Established: {uni['established']}\n"
        content += f"Campus Size: {uni['campus_size_acres']} acres\n"
        content += f"Courses Offered: {', '.join(uni['courses_offered'])}\n"
        fee = uni['fees_per_year_inr']
        content += f"Fees per year (INR): Tuition: {fee['tuition_fee']}, Hostel & Mess: {fee['hostel_and_mess']}, Other: {fee['other_fees']}, Total Approx: {fee['total_approx']}\n"
        place = uni['placements']
        content += f"Placements: Highest Package {place['highest_package_lpa']} LPA, Average Package {place['average_package_lpa']} LPA, Placement Percentage: {place['placement_percentage']}%\n"
        content += f"Top Recruiters: {', '.join(place['top_recruiters'])}\n"
        content += f"Facilities: {', '.join(uni['facilities'])}\n"
        content += f"Ranking: {uni['ranking']}\n"
        content += f"Description: {uni['description']}\n"
        
        # Each University's entire text is basically one document here (could be chunked further if larger, but good for now)
        doc = Document(page_content=content, metadata={"name": uni["name"], "acronym": uni["acronym"]})
        documents.append(doc)

    print("Initializing HuggingFace Embeddings (Local & Free)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(documents, embeddings)
    
    print(f"Saving vector store to {index_path}...")
    vectorstore.save_local(index_path)
    print("Index creation complete!")

if __name__ == "__main__":
    create_index()
