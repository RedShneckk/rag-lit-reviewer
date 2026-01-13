# RAG Lit Reviewer (Vanilla JavaScript)

## Project Description

This project is a web-based application designed to perform **AI-assisted literature reviews** from scientific PDF documents.

The application implements a **Retrieval-Augmented Generation (RAG)** pipeline that runs **entirely in the browser**, without any backend server. It allows users to upload academic PDFs, extract and index their content, perform semantic search, and generate a **structured literature review** using a locally executed language model.


## Main Features

### 1. Document Ingestion

* PDF upload via drag-and-drop or file selection.
* Text extraction using **PDF.js**.
* Text chunking with overlap.
* Display of ingestion statistics (number of PDFs, characters, chunks).

### 2. Local Vector Database

* Embedding generation using **Transformers.js** (`Xenova/all-MiniLM-L6-v2`).
* Local storage of vectors and metadata in JavaScript memory.
* **Cosine similarity**–based semantic search.
* Top-K relevant text excerpts display.

### 3. WebLLM Chat & Literature Review

* Local language model loading via **WebLLM**.
* Client-side chat history management.
* Structured *Literature Review* mode:

  * Introduction
  * Main themes
  * Limitations
  * Conclusion
* Model responses are **strictly constrained to the retrieved excerpts**.


## Project Structure

/
├── index.html
├── styles.css
├── app.js
├── vendor/
│   └── pdfjs/
│       ├── pdf.min.js
│       └── pdf.worker.min.js

* **index.html**: user interface structure.
* **styles.css**: visual styling.
* **app.js**: application logic (ingestion, embeddings, search, chat).
* **vendor/pdfjs/**: local PDF.js dependencies.


## Running the Project

### Requirements

* **Google Chrome (desktop)** is recommended.
* **WebGPU** support is required for text generation with WebLLM.
* No backend, database, or user account is required.

### Local Execution

From the project directory:
python -m http.server 8000
Then open:
http://localhost:8000

## Usage – Literature Review

1. Upload one or more PDF documents.
2. Index the extracted text embeddings.
3. Load a WebLLM model.
4. Select the *Literature Review* mode.
5. Enter an academic query, for example:

> *Provide a structured literature review of the main findings discussed in the provided documents.*

The model generates a structured review **exclusively based on the retrieved document excerpts**, without relying on external knowledge.


## Local AI & Privacy

This application follows a **Local AI by design** approach:

* Uploaded PDF files **never leave the browser**.
* Text extraction, chunking, embeddings, and semantic search are performed **entirely client-side**.
* Language models are downloaded from WebLLM sources and **cached locally in the browser**.
* **No user data is sent to any external server**.




