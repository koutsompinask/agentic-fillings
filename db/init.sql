-- Runs once, when the database volume is first created (docker-entrypoint-initdb.d).
-- Enables the pgvector extension. Tables are created by the application code.
CREATE EXTENSION IF NOT EXISTS vector;
