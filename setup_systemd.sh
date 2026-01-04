#!/bin/bash
set -e

echo "=== PaddleOCRVL Systemd Service Setup ==="
echo ""

# Get current directory
INSTALL_DIR=$(pwd)
SERVICE_USER=$USER
PORT=8000
WORKERS=1

echo "Configuration:"
echo "  Install Directory: $INSTALL_DIR"
echo "  Service User: $SERVICE_USER"
echo "  Port: $PORT"
echo "  Workers: $WORKERS"
echo ""

# Verify files exist
if [ ! -f "$INSTALL_DIR/main.py" ]; then
    echo "Error: main.py not found in $INSTALL_DIR"
    exit 1
fi

if [ ! -f "$INSTALL_DIR/base_env/bin/python" ]; then
    echo "Error: base_env not found. Run 'make setup' first."
    exit 1
fi

# Create systemd service file
echo "Creating systemd service file..."
sudo tee /etc/systemd/system/paddleocr-service.service > /dev/null <<EOF
[Unit]
Description=PaddleOCRVL FastAPI Service
After=network.target

[Service]
Type=simple
User=$SERVICE_USER
WorkingDirectory=$INSTALL_DIR
Environment="PATH=$INSTALL_DIR/base_env/bin:/usr/local/bin:/usr/bin:/bin"
ExecStart=$INSTALL_DIR/base_env/bin/uvicorn main:app --host 0.0.0.0 --port $PORT --workers $WORKERS
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

# Resource limits (adjust as needed)
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF

echo "✓ Service file created at /etc/systemd/system/paddleocr-service.service"
echo ""

# Reload systemd
echo "Reloading systemd daemon..."
sudo systemctl daemon-reload
echo "✓ Daemon reloaded"
echo ""

# Enable service
echo "Enabling service to start on boot..."
sudo systemctl enable paddleocr-service.service
echo "✓ Service enabled"
echo ""

# Start service
echo "Starting service..."
sudo systemctl start paddleocr-service.service
echo "✓ Service started"
echo ""

# Wait a moment for service to start
sleep 2

# Check status
echo "Checking service status..."
sudo systemctl status paddleocr-service.service --no-pager || true
echo ""

# Test the service
echo "Testing service endpoint..."
sleep 3
if curl -s http://localhost:$PORT/health > /dev/null 2>&1; then
    echo "✓ Service is responding on http://localhost:$PORT"
else
    echo "⚠ Service may not be ready yet, check logs with:"
    echo "  sudo journalctl -u paddleocr-service.service -f"
fi

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Service Commands:"
echo "  Status:  sudo systemctl status paddleocr-service"
echo "  Start:   sudo systemctl start paddleocr-service"
echo "  Stop:    sudo systemctl stop paddleocr-service"
echo "  Restart: sudo systemctl restart paddleocr-service"
echo "  Logs:    sudo journalctl -u paddleocr-service -f"
echo "  Disable: sudo systemctl disable paddleocr-service"
echo ""
echo "Service URL: http://localhost:$PORT"
echo ""
echo "Test with Python client:"
echo "  python client.py document.pdf"
