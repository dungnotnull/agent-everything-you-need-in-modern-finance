"""
MEYNIMF Kubernetes Deployment Manifests.
Generates K8s YAML manifests for production deployment.
"""


def generate_api_deployment() -> str:
    """Generates Kubernetes Deployment manifest for the API gateway."""
    return """apiVersion: apps/v1
kind: Deployment
metadata:
  name: meynimf-api
  labels:
    app: meynimf-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: meynimf-api
  template:
    metadata:
      labels:
        app: meynimf-api
    spec:
      containers:
      - name: api
        image: meynimf/api:latest
        ports:
        - containerPort: 8000
        env:
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: meynimf-secrets
              key: database-url
        - name: REDIS_URL
          valueFrom:
            secretKeyRef:
              name: meynimf-secrets
              key: redis-url
        resources:
          requests:
            memory: "512Mi"
            cpu: "250m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 10
"""


def generate_api_service() -> str:
    """Generates Kubernetes Service manifest for the API."""
    return """apiVersion: v1
kind: Service
metadata:
  name: meynimf-api-service
spec:
  selector:
    app: meynimf-api
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer
"""


def generate_worker_deployment() -> str:
    """Generates Kubernetes Deployment for background workers."""
    return """apiVersion: apps/v1
kind: Deployment
metadata:
  name: meynimf-worker
  labels:
    app: meynimf-worker
spec:
  replicas: 2
  selector:
    matchLabels:
      app: meynimf-worker
  template:
    metadata:
      labels:
        app: meynimf-worker
    spec:
      containers:
      - name: worker
        image: meynimf/worker:latest
        env:
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: meynimf-secrets
              key: database-url
        - name: REDPANDA_BROKERS
          valueFrom:
            configMapKeyRef:
              name: meynimf-config
              key: redpanda-brokers
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
"""


def generate_monitoring_deployment() -> str:
    """Generates Kubernetes Deployment for Prometheus monitoring."""
    return """apiVersion: apps/v1
kind: Deployment
metadata:
  name: meynimf-monitoring
  labels:
    app: meynimf-monitoring
spec:
  replicas: 1
  selector:
    matchLabels:
      app: meynimf-monitoring
  template:
    metadata:
      labels:
        app: meynimf-monitoring
    spec:
      containers:
      - name: prometheus
        image: prom/prometheus:v2.50.0
        ports:
        - containerPort: 9090
        volumeMounts:
        - name: prometheus-config
          mountPath: /etc/prometheus
      volumes:
      - name: prometheus-config
        configMap:
          name: meynimf-prometheus-config
"""


def generate_configmap() -> str:
    """Generates Kubernetes ConfigMap."""
    return """apiVersion: v1
kind: ConfigMap
metadata:
  name: meynimf-config
data:
  redpanda-brokers: "redpanda:9092"
  log-level: "INFO"
  metrics-port: "9090"
"""


def generate_prometheus_config() -> str:
    """Generates Prometheus scrape configuration."""
    return """apiVersion: v1
kind: ConfigMap
metadata:
  name: meynimf-prometheus-config
data:
  prometheus.yml: |
    global:
      scrape_interval: 15s
    scrape_configs:
      - job_name: 'meynimf-api'
        static_configs:
          - targets: ['meynimf-api-service:80']
        metrics_path: /metrics
      - job_name: 'meynimf-worker'
        static_configs:
          - targets: ['meynimf-worker:9090']
"""


def generate_all_manifests() -> dict[str, str]:
    """Generates all Kubernetes manifests."""
    return {
        "api-deployment.yaml": generate_api_deployment(),
        "api-service.yaml": generate_api_service(),
        "worker-deployment.yaml": generate_worker_deployment(),
        "monitoring-deployment.yaml": generate_monitoring_deployment(),
        "configmap.yaml": generate_configmap(),
        "prometheus-config.yaml": generate_prometheus_config(),
    }
