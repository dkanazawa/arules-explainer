FROM r-base:4.3.0

# arules と optparse をインストール
RUN Rscript -e "install.packages(c('arules', 'optparse'), repos='https://cloud.r-project.org')"

WORKDIR /app
COPY arules_explainer/r_scripts/run_arules.R /app/

ENTRYPOINT ["Rscript", "/app/run_arules.R"]
