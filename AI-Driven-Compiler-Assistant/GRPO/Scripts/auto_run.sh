#!/bin/bash

source ~/env2/bin/activate

while true; do
    echo "Starting GRPO Training..."
    
    REWARD_WORKERS=4 python ~/run_phase4.py
    
    if [ $? -eq 0 ]; then
        echo "Training completed successfully. Exiting."
        break
    fi
    
    echo "🚨 Script crashed or stopped! Restarting in 20 seconds..."
    sleep 20
done