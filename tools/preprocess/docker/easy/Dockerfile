FROM python:3.12-slim

# Install libgl for opencv support
RUN apt-get update && \
    apt-get install -y \
        curl \
        libgl1 \
        libglib2.0-0 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install the same MinerU version as the client.
RUN python3 -m pip install -U 'mineru[torch]==4.2.3' --break-system-packages && \
    python3 -m pip cache purge

# Keep build-time model downloads and runtime selection aligned, including builds without a GPU.
ENV MINERU_MODEL_SMALL_BACKEND=torch \
    MINERU_MODEL_VLM_ENGINE=llama-cpp

# Download the Torch bundle and original VLM weights.
RUN /bin/bash -c "mineru-kit models download --tier standard --small-backend torch --vlm-engine llama-cpp -s huggingface"

# Set the entry point to activate the virtual environment and run the command line tool
ENTRYPOINT ["/bin/bash", "-c", "export MINERU_MODEL_SOURCE=local && exec \"$@\"", "--"]
