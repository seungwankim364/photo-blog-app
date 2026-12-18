#base image is pythhon 3.12
FROM python:3.12-slim AS base

# Set the working directory in the container
WORKDIR /app

# run as non-root user
RUN useradd --create-home app

# Copy the requirements file into the container
COPY pyproject.toml ./

# Copy the application code into the container
COPY app ./app

# Environement variables
ENV PYTHONUNBUFFERED=1


# First build API
FROM base AS api

# run pip install to install dependencies
RUN pip install --no-cache-dir .


# Copy migration
COPY migrations ./migrations

# Copy alembic
COPY alembic.ini ./

# Set the user to the non-root user
USER app

# Expose the port the app runs on
EXPOSE 8000

# command to run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Second build is the worker
FROM base AS worker

# run pip install to install dependencies
RUN pip install --no-cache-dir '.[ml]'

# Set the user to the non-root user
USER app

# command to run the worker
CMD ["python", "-m", "app.workers.upload_worker"]

