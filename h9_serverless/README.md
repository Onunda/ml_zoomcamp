### mlzoomcamp @Alexey Grigorev 2026

Ran serverless ML locally in Module 9 of #mlzoomcamp.
* ✅ Reproduced ONNX preprocessing 
* ✅ Tested the Lambda-compatible handler 
* ✅ Invoked the container locally


# Serverless Deep Learning
##  Container

> docker build -t mlzoomcamp-2026-serverless .
> docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless

```text
$ curl -s \
  -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
```

### Results
#### Container
```text
{"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": "{\"straight_probabilit
y\": 0.727697, \"straight\": true}"}
```

### Local
[Notebook results and test ](https://github.com/Onunda/ml_zoomcamp/blob/main/h9_serverless/notebook/hair_classifier.ipynb)

[Link](https://datatalks.club/courses/ml-zoomcamp/2026/homework/hw09/intro)