#base image is pythhon 3.12
FROM python:3.12-slim AS base

# Set the working directory in the container
WORKDIR /app

# run as non-root user
RUN useradd --create-home app

# Copy the requirements file into the container
COPY --chown=app:app pyproject.toml ./

# Copy the application code into the container
COPY --chown=app:app app ./app

# Environement variables
ENV PYTHONUNBUFFERED=1


# First build API
FROM base AS api

# run pip install to install dependencies
RUN pip install --no-cache-dir .

# Set the user to the non-root user
USER app

# Copy migration
COPY --chown=app:app migrations ./migrations

# Copy alembic
COPY --chown=app:app alembic.ini ./

# Expose the port the app runs on
EXPOSE 8000

# command to run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Second build is the worker
FROM base AS worker

# run pip install as CPU by using torch
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# run pip install to install dependencies
RUN pip install --no-cache-dir '.[ml]'

# Set the user to the non-root user
USER app

# command to run the worker
CMD ["python", "-m", "app.workers.upload_worker"]

