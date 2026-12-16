#!/bin/bash
set -euo pipefail
export AWS_DEFAULT_REGION=ap-northeast-2

# Creates <name>-dlq, then <name> pointing at it. Prints the queue's ARN.
# Logs go to stderr so they don't end up in the captured ARN.
make_queue() {
  local name=$1 visibility=$2
  echo "Creating $name with DLQ..." >&2

  local dlq_url dlq_arn url
  dlq_url=$(awslocal sqs create-queue --queue-name "$name-dlq" --query QueueUrl --output text)
  dlq_arn=$(awslocal sqs get-queue-attributes --queue-url "$dlq_url" \
    --attribute-names QueueArn --query Attributes.QueueArn --output text)

  url=$(awslocal sqs create-queue --queue-name "$name" \
    --attributes "{\"VisibilityTimeout\":\"$visibility\",\"RedrivePolicy\":\"{\\\"deadLetterTargetArn\\\":\\\"$dlq_arn\\\",\\\"maxReceiveCount\\\":\\\"5\\\"}\"}" \
    --query QueueUrl --output text)
  awslocal sqs get-queue-attributes --queue-url "$url" \
    --attribute-names QueueArn --query Attributes.QueueArn --output text
}

#create the S3 bucket
echo "Creating S3 bucket..."
awslocal s3 mb s3://photoblog-originals

#queues: S3 event -> uploads -> analyze (CLIP, slow on first load) -> crop
UPLOADS_ARN=$(make_queue photoblog-uploads 60)
make_queue photoblog-analyze 120 >/dev/null
make_queue photoblog-straighten 120 >/dev/null
make_queue photoblog-compose 120 >/dev/null

#S3 to SQS event notification configuration (uploads queue only)
echo "Setting the S3 to SQS event notification configuration..."
awslocal s3api put-bucket-notification-configuration \
    --bucket photoblog-originals \
    --notification-configuration '{
        "QueueConfigurations": [
            {
                "QueueArn": "'"$UPLOADS_ARN"'",
                "Events": ["s3:ObjectCreated:*"],
                "Filter": {
                    "Key": {
                        "FilterRules": [
                            {"Name": "prefix", "Value": "originals/"}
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