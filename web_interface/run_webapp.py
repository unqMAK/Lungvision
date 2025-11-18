#!/usr/bin/env python3
"""
COVID-19 CT Severity Predictor Web Application Runner

This script starts the Flask web application for COVID-19 CT scan analysis.
"""

import os
import sys
import traceback
from pathlib import Path

# Add the parent directory to the Python path
current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
root_dir = parent_dir.parent

print(f"Current directory: {current_dir}")
print(f"Parent directory: {parent_dir}")
print(f"Root directory: {root_dir}")

if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# Print sys.path to debug import issues
print("Python path:")
for p in sys.path:
    print(f"  {p}")

# Import app from the web interface
try:
    from app import app
    print("Successfully imported app")
except ImportError as e:
    print(f"Error importing app: {e}")
    traceback.print_exc()
    sys.exit(1)

if __name__ == '__main__':
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='Run COVID-19 CT Web Interface')
    parser.add_argument('--host', type=str, default='127.0.0.1',
                        help='Host to run the web server on (use 127.0.0.1 for localhost or 0.0.0.0 for all interfaces)')
    parser.add_argument('--port', type=int, default=5000,
                        help='Port to run the web server on')
    parser.add_argument('--debug', action='store_true',
                        help='Run in debug mode')
    
    args = parser.parse_args()
    
    # Print startup message
    print(f"Starting COVID-19 CT Severity Predictor Web Interface")
    
    # Show the proper URL to access the application
    if args.host == '0.0.0.0':
        import socket
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        print(f"Server running on all interfaces.")
        print(f"Access locally via: http://localhost:{args.port}/")
        print(f"Access on network via: http://{local_ip}:{args.port}/")
    else:
        display_host = 'localhost' if args.host == '127.0.0.1' else args.host
        print(f"Server will be available at http://{display_host}:{args.port}/")
    
    print("Press Ctrl+C to stop the server")
    
    try:
        # Run the app
        app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
    except Exception as e:
        print(f"Error starting the server: {e}")
        traceback.print_exc() 