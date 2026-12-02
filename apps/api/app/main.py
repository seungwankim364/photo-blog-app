from fastapi import FastAPI

from app.routers import health, photos, posts, uploads

app = FastAPI(title="Photo Blog API")
app.include_router(health.router)
app.include_router(photos.router)
app.include_router(posts.router)
app.include_router(uploads.router)
