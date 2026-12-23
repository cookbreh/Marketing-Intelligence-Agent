"""Test AWS connection and services."""

import sys

sys.path.insert(0, ".")


def check_aws_connection():
    """Test AWS services connectivity."""
    print("=" * 50)
    print("AWS CONNECTION TEST")
    print("=" * 50)

    # 1. Check settings
    print("\n1. Checking AWS Configuration...")
    try:
        from src.config.settings import get_settings

        settings = get_settings()

        print(f"   AWS Region: {settings.aws_region or 'NOT SET'}")

        if settings.aws_access_key_id:
            key = settings.aws_access_key_id.get_secret_value()
            print(f"   Access Key: {key[:4]}...{key[-4:]} (configured)")
        else:
            print("   Access Key: NOT CONFIGURED")

        if settings.aws_secret_access_key:
            print("   Secret Key: ******** (configured)")
        else:
            print("   Secret Key: NOT CONFIGURED")

        aws_configured = bool(settings.aws_access_key_id and settings.aws_secret_access_key)

        if not aws_configured:
            print("\n   ⚠ AWS credentials not found in .env file")
            print("   Add these to your .env file:")
            print("   AWS_ACCESS_KEY_ID=your_key")
            print("   AWS_SECRET_ACCESS_KEY=your_secret")
            print("   AWS_REGION=us-east-1")
            return False

    except Exception as e:
        print(f"   ✗ Error loading settings: {e}")
        return False

    # 2. Test Comprehend
    print("\n2. Testing Amazon Comprehend...")
    try:
        from src.aws.comprehend import get_comprehend_client

        client = get_comprehend_client()

        if client and client.enabled:
            # Test sentiment analysis
            result = client.analyze_sentiment("This product is amazing! I love it.")

            if result.get("source") == "comprehend":
                print("   ✓ Comprehend connected!")
                print(
                    f"   Test result: {result['sentiment']} (confidence: {max(result['scores'].values()):.2%})"
                )
            else:
                print("   ⚠ Using fallback (local) - AWS might not be accessible")
                print(f"   Result: {result}")
        else:
            print("   ✗ Comprehend client not available")

    except Exception as e:
        print(f"   ✗ Comprehend error: {e}")

    # 3. Test direct boto3 connection
    print("\n3. Testing direct AWS connection (STS)...")
    try:
        import boto3

        from src.config.settings import get_settings

        settings = get_settings()

        sts = boto3.client(
            "sts",
            region_name=settings.aws_region,
            aws_access_key_id=settings.aws_access_key_id.get_secret_value()
            if settings.aws_access_key_id
            else None,
            aws_secret_access_key=settings.aws_secret_access_key.get_secret_value()
            if settings.aws_secret_access_key
            else None,
        )

        identity = sts.get_caller_identity()
        print("   ✓ AWS Connected!")
        print(f"   Account: {identity['Account']}")
        print(f"   User ARN: {identity['Arn']}")

    except Exception as e:
        print(f"   ✗ AWS connection failed: {e}")
        return False

    print("\n" + "=" * 50)
    print("TEST COMPLETE")
    print("=" * 50)
    return True


if __name__ == "__main__":
    check_aws_connection()
