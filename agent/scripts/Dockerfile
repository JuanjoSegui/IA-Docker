FROM python:3.11-slim

WORKDIR /app

COPY index_folder.py watcher.py ./

RUN pip install --no-cache-dir qdrant-client pdfminer.six python-docx openpyxl requests

CMD ["python", "watcher.py"]