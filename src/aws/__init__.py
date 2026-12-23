"""AWS service integrations."""

from src.aws.bedrock import BedrockClient
from src.aws.cache import QueryCache
from src.aws.cloudwatch import CloudWatchMetrics
from src.aws.cognito import CognitoAuth
from src.aws.comprehend import ComprehendClient, get_comprehend_client
from src.aws.s3 import S3DataStore

__all__ = [
    "QueryCache",
    "BedrockClient",
    "CloudWatchMetrics",
    "CognitoAuth",
    "S3DataStore",
    "ComprehendClient",
    "get_comprehend_client",
]
