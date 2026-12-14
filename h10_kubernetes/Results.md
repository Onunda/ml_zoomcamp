##  #mlzoomcamp @Alexey Grigorev

## Kubernetes and Model Serving

### Docker

1. deploy lead-scoring API from H5_deployment to a local Kubernetes cluster created with kind
```text
cd ../h5_deployment
docker build -t zoomcamp-model:2026-hw10 .
docker run --rm -p 9696:9696 zoomcamp-model:2026-hw10

```
![Docker image creation](assets/docker_1.PNG "docker image")

![docker run](assets/docker_2.PNG "docker run :9696")

In another terminal, verify the API:
```text
cd ../h5_deployment

python q6_test.py
```

![Api verification](assets/ans1.PNG "test")

Stop the local container before creating the Kubernetes service, then move to the manifest directory:
```text
cd ../10-kubernetes
```

### kubectl and kind environment check

![Environment check](assets/answer2.PNG "test")

### Cluster creation

![Cluster creation](assets/ans3.PNG "test")

![Cluster creation](assets/ans3-2.PNG "test")

### Default service type

![Architecture diagram](assets/ans4.PNG "test")

### Load local image
 Loading exact image into the named cluster:
NB: What worked for me with loading

```text
kind load docker-image zoomcamp-model:2026-hw10 \
  --name mlzoomcamp-2026
```
![Load local image](assets/ans5-1.PNG "test")
![Load local image](assets/ans5-2.PNG "test")

### Deploy the API
```text
kubectl apply -f deployment.yaml --context kind-mlzoomcamp-2026
kubectl rollout status deployment/subscription --context kind-mlzoomcamp-2026
kubectl get pods --context kind-mlzoomcamp-2026
```
![Deploy API](assets/ans6-1.PNG "test")
![Deployment ](assets/ans6-2.PNG "test")

### Expose the deployment
```text
kubectl apply -f service.yaml --context kind-mlzoomcamp-2026
kubectl get service subscription --context kind-mlzoomcamp-2026
```
![Service](assets/ans7.PNG "test")
![Subscription](assets/ans7-2-check.PNG "test")

#### Forward the service port and run the same client:

```text
kubectl port-forward service/subscription 9696:80 \
  --context kind-mlzoomcamp-2026
python ../05-deployment/q6_test.py
```
![Port forward](assets/ans7-test1.PNG "test")
![q6 test deployment](assets/ans7-test-2.PNG "test")

#### Autoscaling
The supplied hpa.yaml uses the current autoscaling/v2 API and declares a fixed range of one to three replicas:

```text
kubectl apply -f hpa.yaml --context kind-mlzoomcamp-2026
kubectl get hpa subscription-hpa --context kind-mlzoomcamp-2026
```

### HPA configuration

```text
kubectl get hpa subscription-hpa --watch
```

### Clean up

```text
kind delete cluster --name mlzoomcamp-2026
```

![Delete cluster](assets/ans_delete_final.PNG "clean up")