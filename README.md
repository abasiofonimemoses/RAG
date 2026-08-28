# UC-02 External Data Assistant

## Overview

The UC-02 External Data Assistant is a Streamlit-based Retrieval-Augmented Generation (RAG) application developed to support the external data description and review process.

The application assists users in reviewing submitted data descriptions, generating improved drafts, and answering guidance-related questions. It uses a collection of guidance documents and regulatory materials to provide contextual assistance through retrieval-augmented generation.

The prototype also supports experimentation with RAG and non-RAG configurations, as well as automated and human evaluation of generated responses.

## Main Features

* Review submitted external data descriptions
* Generate improved data description drafts
* Answer guidance-related questions
* Support different review scopes and review modes
* Retrieve contextual information from guidance and regulatory documents
* Compare outputs generated with and without RAG
* Store experiment outputs for subsequent analysis
* Run local and runtime evaluations
* Support human evaluation and benchmark scenarios

## Project Structure

```text
uc02_external_data_assistant/
├── data/
├── evaluation/
├── experiment_outputs/
├── rag_docs/
├── src/
│   ├── agents/
│   ├── prompts/
│   ├── services/
│   ├── tools/
│   ├── utils/
│   ├── app.py
│   ├── chunking.py
│   └── rag_milvus.py
├── tests/
├── README.md
└── requirements.txt
```

### Folder and File Descriptions

* `src/`: Main application source code.
* `src/agents/`: Agent definitions and related workflow logic.
* `src/prompts/`: Prompts used by the application.
* `src/services/`: Application and experiment-related services.
* `src/tools/`: Tools used by the application components.
* `src/utils/`: Supporting utility functions.
* `src/app.py`: Main Streamlit application entry point.
* `src/chunking.py`: Document preprocessing and chunking functionality.
* `src/rag_milvus.py`: RAG and Milvus-based retrieval functionality.
* `data/`: Input templates and application data.
* `rag_docs/`: Documents used as the knowledge base for the retrieval system.
* `evaluation/`: Benchmark scenarios, evaluation scripts, human evaluation files, and evaluation results.
* `experiment_outputs/`: Outputs and logs generated during application experiments.
* `tests/`: Tests for application components.

## Generated Files

Some files and directories used by the application are generated locally and are not included in the Git repository. These include:

* `venv/`: Local Python virtual environment
* `rag_index/`: Generated retrieval index
* `milvus.db`: Local Milvus Lite database
* `__pycache__/`: Python cache files

These files can be recreated when setting up and running the application.

## Requirements

Before running the application, ensure that the following are available:

* Python 3.12
* Access to the required language model
* Ollama with the required model configured
* Access to the DGX environment or an equivalent compatible environment
* Required Python packages listed in `requirements.txt`

## Installation

### 1. Clone the repository

Clone the repository and navigate to the project directory:

```bash
git clone <repository-ssh-url>
cd uc-02-external-data-assistant
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the virtual environment

```bash
source venv/bin/activate
```

### 4. Install the required dependencies

```bash
pip install -r requirements.txt
```

## Preparing the RAG Knowledge Base

The generated RAG index and Milvus database are not stored in the Git repository and must be recreated from the documents contained in `rag_docs/` before using the RAG functionality.

```bash
python src/rag_milvus.py
```

## Running the Application

Once the environment has been configured and the RAG knowledge base has been prepared, launch the application from the project root:

```bash
streamlit run src/app.py
```

Streamlit will display the address where the application can be accessed.

## Evaluation

Evaluation scripts, benchmark scenarios, human evaluation files, and generated evaluation results are available in:

```text
evaluation/
```

The project supports local evaluation, runtime evaluation, benchmark-based testing, and human evaluation of generated responses.

