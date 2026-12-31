# Fordham University AI Assistant: An Engineering Case Study

## **Executive Summary**
I engineered a **Retrieval-Augmented Generation (RAG)** agent that answers questions about Fordham University. The goal was to turn about 9,500 scraped web pages into a responsive, verifiable and cost-efficient assistant. It is a student project, not an official Fordham service.

What started as a simple chatbot evolved into a lesson in **cloud deployment optimization, vector search engineering, and UI/UX design**.

---

## **Technical Architecture**

### **1. The RAG Pipeline (Retrieval-Augmented Generation)**
Instead of relying on a model's training data, I built a system that looks up saved copies of Fordham's pages for each question.
*   **Ingestion**: Scraped about **9,500 pages** (course catalogs, faculty bios, event pages) and split them into about **45,000 unique passages**.
*   **Embeddings**: Switched from local HuggingFace models to **OpenAI `text-embedding-3-small`**.
    *   *Why?* Local embedding (e.g., BERT/Sentence-Transformers) was CPU-heavy and slow for this many passages, and its libraries were too large for the cloud server.
*   **Vector Search**: Pre-computed embeddings into a NumPy array (`embeddings.npy`) for in-memory cosine similarity search, which takes about 0.05 seconds. No heavy vector database (like Pinecone) was needed for this scale, reducing complexity and cost.
*   **Hybrid Search Implementation**: To solve the "Exact Match" problem (keywords like course codes or acronyms), I implemented a **Weighted Hybrid Search**.
    *   **70% Vector Score**: Captures semantic meaning (e.g., "computer science class" -> "CISC 4000").
    *   **30% BM25 Score**: Captures exact keyword matches (e.g., "GSB", "CISC").
    *   *Result*: Finds exact terms that vector search alone can miss.

### **2. Token Efficiency & Context Window Management**
LLMs have finite context windows. Sending 9,500 pages is impossible and expensive. I implemented strict **Context Engineering**:
*   **Top-K Retrieval**: Each search returns only the **top 5** website passages and up to 6 passages from the current admissions documents.
*   **Sliding Window Memory**: Only the **last 6 messages** are sent with a new question. This keeps the prompt lean while maintaining conversational continuity.
*   **Model Selection**: Defaulted to `gpt-4o-mini`, which costs **94% less per token** than GPT-4o. In my tests a typical question cost about a tenth of a cent.

### **3. From Chatbot to Agent**
The first version ran one search per question. Now the model chooses from **six read-only tools** (search, program cost, school tuition, program comparison, deadlines and office contacts) and can use several before it answers. Gabelli program totals, price differences and deadline status are calculated in code, not by the model.

---

## **Key Engineering Challenges & Solutions**

### **Challenge 1: The "Deployment Hell" (Resource Constraints)**
**The Problem**: My initial deployment on Streamlit Cloud crashed instantly.
*   *Error*: "Memory Limit Exceeded" / "Disk Space Full".
*   *Cause*: I was trying to install `torch` and `sentence-transformers` (1GB+ libraries) to run embeddings locally on the cloud server.

**The Solution: Decoupled Architecture**
I re-architected the app to separate **Build Time** from **Run Time**.
1.  **Offline Processing**: I moved the heavy embedding generation to my local machine.
2.  **Artifact Deployment**: I saved the vectors to a lightweight file (`processed_fordham.pkl` at first, now a NumPy array and a separate file of passages).
3.  **Lean Runtime**: The cloud app no longer installs `torch` or `sentence-transformers`. It simply loads the pre-computed arrays and uses API calls.
    *   *Result*: Build time dropped from **15 minutes to 30 seconds**. App size reduced by **90%**.

### **Challenge 2: Git Large File Storage (LFS)**
**The Problem**: GitHub rejected my push because the vector file was >100MB.
**The Solution**: Implemented **Git LFS** to pointer-ize large assets, keeping the repository clean. I later moved the data files to a **Hugging Face dataset**, which the app downloads on first start.

### **Challenge 3: Confident Answers That Were Wrong**
**The Problem**: The assistant sometimes gave a price that was made up, or a real price for the wrong program. Asked for law school tuition, it once answered $66,000, which is not on its tuition page, and once gave the undergraduate price.
*   *Cause*: Search saw tuition pages in small pieces, many of which never named the school, so the model filled the gap.

**The Solution**:
1.  A tool that opens a school's **whole official tuition page**, with its academic year.
2.  A check in code that every dollar amount and date in an answer came from a lookup, and that each price matches its program and year. A mismatch gets one retry, and is then removed or corrected with a note.
3.  *Result*: Law school tuition now comes back as $78,078 (2025-26), matching the saved official page. More than 130 automated checks cover the search, tools, answers and limits.

### **Challenge 4: The "Sticky" Tokenizer & Messy Data**
**The Problem**: The AI refused to answer "What is the tuition?" even though the data existed.
*   *Cause*: The scraped markdown table was messy (`Group****Rate`), gluing words together. The standard tokenizer saw `"Group****Rate"` as one unknown word.
*   *Correction*: Implemented a **Regular Expression Tokenizer** (`re.findall(r'\w+')`) to split text on non-alphanumeric characters.
*   *Outcome*: The system could finally "read" the hidden tuition data without needing a full re-scrape.

### **Challenge 5: Memory Leaks on Cloud**
**The Problem**: An earlier version crashed after the 2nd question on Streamlit Cloud.
*   *Analysis*: The combination of `BM25` index (100MB), `Embeddings` (500MB), and search history was hitting the container's memory limit. Objects weren't being released fast enough, and I later found that each query also made a temporary copy of the 555MB embeddings.
*   *First fix*: Implemented **aggressive manual Garbage Collection** (`gc.collect()`) after data loading and before every search query.
*   *Later fix*: Removed **about 45,000 duplicate passages** and prepared the vectors once at startup, so a search no longer copies them.
*   *Result*: Peak memory of about 1.6GB when measured on my Mac.

---

## **Final Outcome**
*   **Performance**: A search takes about 0.4 seconds. Full answers usually take 5 to 10 seconds, because the agent may look up several things.
*   **UX**: Maroon collegiate design with example questions, tested at desktop and phone sizes.
*   **Trust**: Links and sources with answers, prices labelled with their year, and unverified figures removed.
*   **Cost control**: 20 questions a day per visitor session and 200 a day in total.

This project demonstrates not just how to *call* an API, but how to **engineer a system** around it that is checked, cost-effective, and user-friendly.

---

## **Current Limitations & Future Work**

The system has these constraints:
1.  **Static Knowledge Base**: The AI only knows what was on the pages when they were scraped. Gabelli graduate prices are for 2026-27; the other schools' saved prices are for 2025-26.
2.  **Context Window Constraints**: To maintain speed and low cost, each search returns a handful of passages. Questions that need hundreds of pages, and some about scholarships or faculty, can get incomplete answers.
3.  **Text-Only Processing**: The current pipeline ingests text. It cannot "see" images, charts, or floor plans buried in PDF documents.
4.  **Language Dependency**: The system is optimized for English queries. While GPT-4o-mini supports multilingual generation, the retrieval system (embeddings) works best with English search terms.

**Future Improvements:**
*   **Automated Cron Jobs**: To re-scrape and update the vector store weekly.
*   **Multimodal RAG**: using GPT-4o's vision capabilities to index images from the university website.

---
**Tech Stack**: Python, Streamlit, OpenAI API (GPT-4o-mini, Embeddings), Pandas, NumPy, Hugging Face (data hosting), CSS/HTML.
