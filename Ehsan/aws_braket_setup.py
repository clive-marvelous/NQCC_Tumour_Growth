#!/usr/bin/env python3
"""
AWS Braket Configuration Helper

This script helps you set up AWS credentials and test access to Braket devices
for running the quantum neural operator on real quantum hardware.
"""

import os
import boto3
import json
from typing import Dict, List, Optional
from datetime import datetime

try:
    from braket.aws import AwsDevice
    from braket.devices import LocalSimulator
    AWS_BRAKET_AVAILABLE = True
except ImportError:
    AWS_BRAKET_AVAILABLE = False


def check_aws_credentials() -> Dict[str, str]:
    """Check if AWS credentials are properly configured."""
    print("🔐 Checking AWS Credentials...")
    
    credentials_status = {
        'access_key': 'Not found',
        'secret_key': 'Not found',
        'region': 'Not found',
        'profile': 'Not found'
    }
    
    # Check environment variables
    if os.getenv('AWS_ACCESS_KEY_ID'):
        credentials_status['access_key'] = 'Found in environment'
    
    if os.getenv('AWS_SECRET_ACCESS_KEY'):
        credentials_status['secret_key'] = 'Found in environment'
    
    if os.getenv('AWS_DEFAULT_REGION'):
        credentials_status['region'] = os.getenv('AWS_DEFAULT_REGION')
    
    # Check AWS credentials file
    try:
        session = boto3.Session()
        if session.get_credentials():
            if credentials_status['access_key'] == 'Not found':
                credentials_status['access_key'] = 'Found in AWS config'
            if credentials_status['secret_key'] == 'Not found':
                credentials_status['secret_key'] = 'Found in AWS config'
        
        if session.region_name and credentials_status['region'] == 'Not found':
            credentials_status['region'] = session.region_name
        
        credentials_status['profile'] = session.profile_name or 'default'
    except Exception as e:
        print(f"   ⚠️  Error checking AWS session: {e}")
    
    # Print status
    for key, status in credentials_status.items():
        symbol = "✅" if status != 'Not found' else "❌"
        print(f"   {symbol} {key.replace('_', ' ').title()}: {status}")
    
    return credentials_status


def test_braket_access() -> Dict[str, any]:
    """Test access to AWS Braket service and devices."""
    print("\n🌐 Testing AWS Braket Access...")
    
    if not AWS_BRAKET_AVAILABLE:
        print("   ❌ AWS Braket SDK not installed")
        return {'braket_available': False}
    
    results = {
        'braket_available': True,
        'service_accessible': False,
        'devices_found': [],
        'simulators_found': [],
        'hardware_found': []
    }
    
    try:
        # Test basic Braket service access
        client = boto3.client('braket')
        
        # List available devices
        response = client.search_devices(filters=[])  # Empty filters to get all devices
        devices = response.get('devices', [])
        
        results['service_accessible'] = True
        results['devices_found'] = devices
        
        print(f"   ✅ Braket service accessible")
        print(f"   📡 Found {len(devices)} devices")
        
        # Categorize devices
        for device in devices:
            device_type = device.get('deviceType', '')
            device_name = device.get('deviceName', '')
            device_arn = device.get('deviceArn', '')
            status = device.get('deviceStatus', '')
            
            device_info = {
                'name': device_name,
                'arn': device_arn,
                'status': status,
                'type': device_type
            }
            
            if 'SIMULATOR' in device_type:
                results['simulators_found'].append(device_info)
            else:
                results['hardware_found'].append(device_info)
        
        # Print device details
        print(f"\n   🖥️  AWS Simulators ({len(results['simulators_found'])}):")
        for sim in results['simulators_found']:
            status_icon = "✅" if sim['status'] == 'ONLINE' else "⚠️"
            print(f"      {status_icon} {sim['name']} - {sim['status']}")
        
        print(f"\n   ⚛️  Quantum Hardware ({len(results['hardware_found'])}):")
        for hw in results['hardware_found']:
            status_icon = "✅" if hw['status'] == 'ONLINE' else "❌"
            print(f"      {status_icon} {hw['name']} - {hw['status']}")
    
    except Exception as e:
        print(f"   ❌ Error accessing Braket service: {e}")
        print(f"      Check your AWS credentials and permissions")
    
    return results


def estimate_costs(n_samples: int = 8, n_epochs: int = 10, shots: int = 100) -> Dict[str, float]:
    """Estimate costs for different quantum devices."""
    print(f"\n💰 Cost Estimation for Quantum Training:")
    print(f"   Training parameters: {n_samples} samples, {n_epochs} epochs, {shots} shots")
    
    # Approximate cost calculations (as of 2024)
    total_executions = n_samples * n_epochs * 2  # Factor of 2 for gradient estimation
    
    costs = {
        'Local Simulator': 0.0,
        'SV1 Simulator': total_executions * 0.075,  # $0.075 per task
        'TN1 Simulator': total_executions * 0.275,  # $0.275 per task
        'IonQ Harmony': total_executions * shots * 0.01,  # ~$0.01 per shot
        'IonQ Aria-1': total_executions * shots * 0.0097,  # ~$0.0097 per shot
        'Rigetti Aspen-M': total_executions * 0.00035,  # ~$0.00035 per task
        'Oxford Lucy': total_executions * 0.00035,  # ~$0.00035 per task
    }
    
    print(f"   💲 Estimated costs:")
    for device, cost in costs.items():
        if cost == 0:
            print(f"      🆓 {device}: Free")
        elif cost < 1:
            print(f"      💚 {device}: ${cost:.3f}")
        elif cost < 10:
            print(f"      💛 {device}: ${cost:.2f}")
        else:
            print(f"      🔴 {device}: ${cost:.2f}")
    
    return costs


def setup_aws_config():
    """Help user set up AWS configuration."""
    print("\n⚙️  AWS Configuration Setup")
    print("=" * 50)
    
    print("\n1. AWS Credentials Setup:")
    print("   Option A: Environment Variables")
    print("     export AWS_ACCESS_KEY_ID=your_access_key")
    print("     export AWS_SECRET_ACCESS_KEY=your_secret_key")
    print("     export AWS_DEFAULT_REGION=us-east-1")
    
    print("\n   Option B: AWS CLI Configuration")
    print("     pip install awscli")
    print("     aws configure")
    
    print("\n   Option C: AWS Credentials File")
    print("     Create ~/.aws/credentials with:")
    print("     [default]")
    print("     aws_access_key_id = your_access_key")
    print("     aws_secret_access_key = your_secret_key")
    print("     region = us-east-1")
    
    print("\n2. AWS Braket Permissions:")
    print("   Your AWS user/role needs these permissions:")
    print("   - AmazonBraketFullAccess (or custom policy)")
    print("   - Access to S3 bucket for results storage")
    
    print("\n3. S3 Bucket Setup:")
    print("   Braket requires S3 bucket for storing results")
    print("   Create bucket: amazon-braket-{region}-{account-id}")
    print("   Example: amazon-braket-us-east-1-123456789012")
    
    print("\n4. Testing Connection:")
    print("   Run this script to test your setup")
    print("   Or try: aws braket search-devices")


def save_device_config(braket_results: Dict) -> str:
    """Save device configuration to JSON file for easy reference."""
    config = {
        'timestamp': datetime.now().isoformat(),
        'available_simulators': braket_results.get('simulators_found', []),
        'available_hardware': braket_results.get('hardware_found', []),
        'recommended_devices': {
            'development': None,  # Local simulator
            'testing': 'arn:aws:braket:::device/quantum-computing/amazon/sv1',
            'production_ionq': 'arn:aws:braket:us-east-1::device/quantum-computing/ionq/Harmony',
            'production_rigetti': 'arn:aws:braket:us-west-1::device/quantum-computing/rigetti/Aspen-M-3'
        }
    }
    
    config_file = 'braket_device_config.json'
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n💾 Device configuration saved to: {config_file}")
    return config_file


def main():
    """Main configuration and testing function."""
    print("🌟 AWS BRAKET CONFIGURATION HELPER")
    print("=" * 50)
    
    # Check AWS credentials
    creds = check_aws_credentials()
    
    # Test Braket access
    braket_results = test_braket_access()
    
    # Estimate costs
    costs = estimate_costs()
    
    # Save configuration
    if braket_results.get('service_accessible'):
        save_device_config(braket_results)
    
    # Recommendations
    print("\n🎯 RECOMMENDATIONS:")
    print("=" * 30)
    
    creds_ready = all(status != 'Not found' for status in creds.values())
    braket_ready = braket_results.get('service_accessible', False)
    
    if creds_ready and braket_ready:
        print("✅ You're ready to run quantum neural operators on AWS Braket!")
        print("\n📋 Next Steps:")
        print("1. Start with local simulator for development")
        print("2. Test with SV1 simulator (small cost)")
        print("3. Run on quantum hardware for final results")
        print("\n🚀 Run the quantum neural operator:")
        print("   python quantum_tumor_growth_braket.py")
    
    elif creds_ready and not braket_ready:
        print("⚠️  AWS credentials are set up, but Braket access failed")
        print("   Check your AWS permissions and Braket service availability")
    
    elif not creds_ready and braket_ready:
        print("❌ AWS credentials need to be configured")
        setup_aws_config()
    
    else:
        print("❌ AWS setup incomplete")
        setup_aws_config()
    
    print(f"\n💡 For help, see: https://docs.aws.amazon.com/braket/")


if __name__ == "__main__":
    main()
