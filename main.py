from fastapi import FastAPI
import time
import mlflow

from agents import build_graph
from schemas import QueryRequest, QueryResponse

app = FastAPI()

graph_app = build_graph()

mlflow.set_experiment("rag_experiments")

@app.post("/ask", response_model=QueryResponse)
def ask(request: QueryRequest):
    start = time.time()

    with mlflow.start_run():
        mlflow.log_param("model", "llama3")

        result = graph_app.invoke({"query": request.question})
        answer = result["final"]

        latency = time.time() - start
        mlflow.log_metric("latency", latency)

    return QueryResponse(answer=answer, latency=latency)