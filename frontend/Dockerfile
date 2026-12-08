# Frontend: nginx serves the website and passes charts to the model API.
FROM nginx:stable-alpine

COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY public /usr/share/nginx/html

# Hosts such as Cloud Run replace PORT with their own value.
# CHART_API_URL can be changed when the container starts.
ENV PORT=80 \
    CHART_API_URL=http://backend:8001/predict \
    CHART_MODELS_URL=http://backend:8001/models \
    CHART_CHECK_URL=http://backend:8001/check-chart \
    CHART_AXIS_URL=http://backend:8001/check-axis \
    NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1 \
    NGINX_ENVSUBST_FILTER="^(PORT|CHART_API_URL|CHART_MODELS_URL|CHART_CHECK_URL|CHART_AXIS_URL|NGINX_LOCAL_RESOLVERS)$"

EXPOSE 80
