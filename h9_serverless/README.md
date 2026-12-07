### mlzoomcamp @Alexey Grigorev 2026

Ran serverless ML locally in Module 9 of #mlzoomcamp.

✅ Reproduced ONNX preprocessing
✅ Tested the Lambda-compatible handler
✅ Invoked the container locally


##  Container
> docker build -t mlzoomcamp-2026-serverless .
> docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless

curl -s \
  -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'

$ curl -s \
  -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'

### results
{"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": "{\"straight_probabilit
y\": 0.727697, \"straight\": true}"}
