FROM python:3.12-slim
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user app.py index.html ./
ENV PYTHONUNBUFFERED=1 DATA=/data
EXPOSE 7860
CMD ["python", "app.py"]
