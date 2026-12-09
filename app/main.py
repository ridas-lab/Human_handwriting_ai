from fastapi import FastAPI

app = FastAPI(title="Handwriting AI")


@app.get("/")
def home():
    return {"message": "Handwriting AI is running"}