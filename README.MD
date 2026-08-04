# AI-Powered PDF Chat Assistant using Retrieval-Augmented Generation (RAG)

A production-ready Multi-Agent Retrieval-Augmented Generation (RAG) system for querying local PDF documents using Large Language Models running locally with Ollama.

## Features

- PDF document ingestion
- Local Vector Database (ChromaDB)
- Semantic Search
- Multi-Agent Workflow
- REST API using FastAPI
- Dockerized deployment
- GitHub Actions CI/CD

## Tech Stack

- Python
- FastAPI
- LangChain
- CrewAI
- Ollama
- ChromaDB
- Sentence Transformers
- Docker
- GitHub Actions

## Architecture

PDFs
↓
Document Loader
↓
Text Splitter
↓
Embeddings
↓
ChromaDB
↓
Research Agent
↓
Writer Agent
↓
Editor Agent
↓
FastAPI