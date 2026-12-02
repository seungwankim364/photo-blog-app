#!/bin/bash
set -euo pipefail
export AWS_DEFAULT_REGION=ap-northeast-2


#create the S3 bucket
echo "Creating S3 bucket..."
awslocal s3 mb s3://photoblog-originals

#create DLQ for the SQS queue first
echo "Creating DLQ for the SQS queue..."
DLQ_URL=$(awslocal sqs create-queue --queue-name photoblog-uploads-dlq --query QueueUrl --output text)
DLQ_ARN=$(awslocal sqs get-queue-attributes --queue-url "$DLQ_URL" \
  --attribute-names QueueArn --query Attributes.QueueArn --output text)


#create the SQS queue
echo "Creating SQS queue..."
QUEUE_URL=$(awslocal sqs create-queue --queue-name photoblog-uploads \
  --attributes "{\"RedrivePolicy\":\"{\\\"deadLetterTargetArn\\\":\\\"$DLQ_ARN\\\",\\\"maxReceiveCount\\\":\\\"5\\\"}\"}" \
  --query QueueUrl --output text)
QUEUE_ARN=$(awslocal sqs get-queue-attributes --queue-url "$QUEUE_URL" \
  --attribute-names QueueArn --query Attributes.QueueArn --output text)



#S3 to SQS event notification configuration
echo "Setting the S3 to SQS event notification configuration..."
awslocal s3api put-bucket-notification-configuration \
    --bucket photoblog-originals \
    --notification-configuration '{
        "QueueConfigurations": [
            {
                "QueueArn": "'$QUEUE_ARN'",
                "Events": ["s3:ObjectCreated:*"],
                "Filter": {
                    "Key": {
                        "FilterRules": [
                            {
                                "Name": "prefix",
                                "Value": "originals/"
                            }
                        ]
                    }
                }
            }
        ]
    }' 
   

#S3 CORS configuration
echo "Setting the S3 CORS configuration..."
awslocal s3api put-bucket-cors \
    --bucket photoblog-originals \
    --cors-configuration '{
        "CORSRules": [
            {
                "AllowedOrigins": ["http://localhost:3000", "https://app.localstack.cloud"],
                "AllowedMethods": ["GET", "PUT", "POST", "DELETE", "HEAD"],
                "AllowedHeaders": ["*"],
                "ExposeHeaders": ["ETag"]
            }
        ]
    }' 