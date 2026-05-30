# VectorDB Engine — Java / Spring Boot

A port of the original C++ / httplib server to **Java 17 + Spring Boot 3**.  
All three search algorithms (BruteForce, KD-Tree, HNSW) and the full RAG pipeline are preserved.

---

## Requirements

| Tool | Version |
|------|---------|
| Java | 17 or later |
| Maven | 3.8+ (or use the Maven wrapper) |
| Ollama | Optional — needed only for RAG/doc features |

---

## Build & Run

```bash
cd vectordb

# Build the fat JAR
mvn clean package -q

# Run it
java -jar target/vectordb-engine-1.0.0.jar
```

Open **http://localhost:8080** in your browser.

---

## Project Structure

```
vectordb/
├── pom.xml
└── src/main/
    ├── java/com/vectordb/
    │   ├── VectorDBApplication.java       ← Spring Boot entry point
    │   ├── controller/
    │   │   └── VectorController.java      ← All REST endpoints
    │   ├── distance/
    │   │   └── DistanceFunctions.java     ← Euclidean / Cosine / Manhattan
    │   ├── model/
    │   │   ├── VectorItem.java
    │   │   └── DocItem.java
    │   └── service/
    │       ├── BruteForce.java
    │       ├── KDTree.java
    │       ├── HNSW.java
    │       ├── VectorDBService.java       ← Demo 16D index
    │       ├── DocumentDBService.java     ← RAG document store
    │       ├── OllamaClient.java          ← HTTP client for Ollama
    │       └── TextChunker.java
    └── resources/
        ├── application.properties
        └── static/
            └── index.html                 ← Unchanged frontend
```

---

## API Endpoints

All endpoints are identical to the original C++ server.

### Demo Vector Endpoints (16D)
| Method | Path | Description |
|--------|------|-------------|
| GET | `/search?v=...&k=5&metric=cosine&algo=hnsw` | KNN search |
| POST | `/insert` | Insert a vector `{metadata, category, embedding}` |
| DELETE | `/delete/{id}` | Remove a vector |
| GET | `/items` | List all vectors |
| GET | `/benchmark?v=...` | Compare BF vs KD vs HNSW latency |
| GET | `/hnsw-info` | HNSW graph structure |
| GET | `/stats` | DB stats |
| GET | `/status` | Ollama status |

### Document / RAG Endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | `/doc/insert` | Add a document `{title, text}` — chunked + embedded |
| DELETE | `/doc/delete/{id}` | Remove a chunk |
| GET | `/doc/list` | List all chunks |
| POST | `/doc/search` | Semantic search `{question, k}` |
| POST | `/doc/ask` | Full RAG answer `{question, k}` |

---

## Ollama Setup (optional, for RAG)

```bash
# Install Ollama from https://ollama.com, then:
ollama pull nomic-embed-text
ollama pull llama3.2
ollama serve
```
