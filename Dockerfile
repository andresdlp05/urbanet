# Imagen reproducible (CPU) para ejecutar/entrenar UrbaNet.
# Para GPU: cambia el índice de torch por el de tu CUDA (ver pytorch.org) o usa requirements.lock.
FROM python:3.12-slim

WORKDIR /app

# libgl1 -> opencv ; graphviz -> grafos ; git por si se instalan repos
RUN apt-get update && apt-get install -y --no-install-recommends \
        git graphviz libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-dev.txt ./
# torch CPU primero; luego el resto (torch ya queda satisfecho y no se reinstala)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .
ENV PYTHONPATH=/app/py

CMD ["python", "-c", "print('UrbaNet container listo. Monta data/ y models/ como volúmenes.')"]
