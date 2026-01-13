# Runpod Training Setup

## 1. Docker Image

Since the dataset is huge (**42GB**), we **DO NOT** include it in the Docker image. The image only contains the code.

### Build & Push

```bash
cd f:/_PROJECT ON GOING/Auto QC/02_Project/02_Function_Test/autoqc-text-change-trainer
docker build -t rapha201133/text-change-trainer:v1 -f docker/Dockerfile .
docker push rapha201133/text-change-trainer:v1
```

## 2. Runpod Setup

1.  **Create Pod**: Use your image `rapha201133/text-change-trainer:v2`.
2.  **GPU**: 1x RTX 4090.
3.  **Volume**: Ensure you have enough disk space (at least 60GB for dataset + system).

## 3. Data Transfer (The 42GB Dataset)

Once the Pod is running, use `rsync` to upload the dataset from your local machine. This is faster and more reliable than zip upload for 1M+ files.
**(Requires SSH Public Key configured in Runpod)**

```powershell
# Upload Zip file (Much Faster)
# -P: Port 10258
scp -P 10258 -i "C:/Users/Xinyu/.ssh/id_runpod" ./datasets/datasets.zip root@203.57.40.212:/app/data/
```

_Note: The target folder inside Docker is `/app/data`._

## 4. Start Training

Connect to the Pod (SSH or Web Terminal) and run:

```bash
# Connect and Start
ssh -p 10258 -t -i C:/Users/Xinyu/.ssh/id_runpod root@203.57.40.212 "TRAIN_JSON=/app/data/processed/train.json VAL_JSON=/app/data/processed/val.json /app/docker/start.sh"
```

**Environment Variables:**
You can adjust params via env vars:

## 5. Troubleshooting

### Error: `toomanyrequests: You have reached your unauthenticated pull rate limit`

**Cause**: Runpod shared IPs often hit Docker Hub's anonymous limit.
**Fix**:

1.  In Runpod "Edit Pod" -> "Template Overrides".
2.  Click **"Select Registry Auth"**.
3.  Add your Docker Hub credentials (Username & Password/AccessToken).
4.  Deploy again. (Authenticated pulls have much higher limits).

### Error: `ssh: connect to host ... port ...: Connection refused`

**Cause**: Pod is not running or SSHD service failed.
**Fix**:

1.  Check Pod logs.
2.  Ensure you have removed any custom "Docker Command" if using the latest image (v2+), or ensure `sleep infinity` is set if using v1.
3.  Restart Pod.
