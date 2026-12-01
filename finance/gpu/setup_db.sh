#!/usr/bin/env bash
# GPU 서버(vast.ai)에 Postgres 16 + pgvector를 설치하고 금융 RAG DB를 만든다.
# 두 폴더(thinkv/, finance/)를 올린 디렉토리에서:   bash thinkv/setup_gpu.sh && bash finance/gpu/setup_db.sh
# 어느 단계든 실패하면 거기서 멈춘다. 여러 번 돌려도 된다(고른 임베딩의 표만 지우고 새로 만든다).
# 서버를 껐다 켜면 Postgres는 저절로 뜨지 않는다. 그때는  pg_ctlcluster 16 main start  한 줄이면 된다(DB는 남아 있다).
# DB 주소는 따로 줄 필요가 없다. ragdb.py의 기본값이 리눅스에서는 여기서 만드는 DB(127.0.0.1:5432)다.
# 임베딩 모델은 FINANCE_EMB로 고른다(기본 kure). 다른 것으로 만들었으면 pilot.py도 같은 값으로 돌려야 한다.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEBIAN_FRONTEND=noninteractive
export HF_HOME="${HF_HOME:-/workspace/hf}"          # thinkv/setup_gpu.sh와 같은 캐시를 쓴다

echo "== 1/5 Postgres 16 + pgvector 설치"
if [ ! -f /usr/share/postgresql/16/extension/vector.control ]; then
  apt-get update -qq
  if ! apt-get install -y -qq postgresql-16 postgresql-16-pgvector; then
    echo "   기본 저장소에 없다(Ubuntu 22.04 등). PostgreSQL 공식 저장소를 더한다"
    apt-get install -y -qq curl ca-certificates lsb-release
    install -d /usr/share/postgresql-common/pgdg
    curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc https://www.postgresql.org/media/keys/ACCC4CF8.asc
    echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" \
      > /etc/apt/sources.list.d/pgdg.list
    apt-get update -qq
    apt-get install -y -qq postgresql-16 postgresql-16-pgvector
  fi
fi

echo "== 2/5 서버 시작 (빌린 서버는 컨테이너라 systemd가 없다)"
pg_ctlcluster 16 main start || [ $? -eq 2 ]      # 2 = 이미 떠 있음. 그 밖의 실패(포트 충돌 등)는 메시지를 보이고 멈춘다
pg_lsclusters

echo "== 3/5 DB와 비밀번호"
su postgres -c "psql -qc \"ALTER USER postgres PASSWORD 'finance'\""
# 한글 조각 번호와 본문을 다루므로 인코딩을 UTF8로 못박는다 (패키지가 만든 기본 클러스터는 UTF8이지만, 손으로 만든 클러스터는 SQL_ASCII일 수 있다)
su postgres -c "psql -tAc \"SELECT 1 FROM pg_database WHERE datname = 'finance'\"" | grep -q 1 \
  || su postgres -c "createdb -E UTF8 -T template0 --locale=C finance"
su postgres -c "psql -d finance -tAc \"SELECT 'DB 인코딩 ' || pg_encoding_to_char(encoding) FROM pg_database WHERE datname = 'finance'\""
su postgres -c "psql -d finance -qc 'CREATE EXTENSION IF NOT EXISTS vector'"
su postgres -c "psql -d finance -tAc \"SELECT 'pgvector ' || extversion FROM pg_extension WHERE extname = 'vector'\""

echo "== 4/5 작은 모델을 미리 받는다 (8B는 setup_gpu.sh가 받았다. 임베딩 모델은 다음 단계에서 받는다)"
mkdir -p "$HF_HOME"
free_gb=$(df -Pk "$HF_HOME" | awk 'NR==2 {print int($4 / 1048576)}')
echo "   $HF_HOME 빈 공간 ${free_gb}GB"
[ "$free_gb" -ge 10 ] || { echo "   빈 공간이 10GB보다 작다. Qwen3-1.7B(4GB)와 임베딩 모델(2GB)을 받을 수 없다"; exit 1; }
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B', allow_patterns=['*.json', '*.safetensors', '*.txt'])"

echo "== 5/5 조각을 임베딩해 DB에 넣고 검색을 확인"
python -m pip install -q "psycopg[binary]==3.3.9"
python finance/gpu/ragdb.py build
python finance/gpu/ragdb.py eval
python finance/gpu/pilot.py --check | tail -1
mkdir -p finance/gpu/result
python -m pip freeze > finance/gpu/result/pip_freeze.txt      # 어떤 버전으로 돌렸는지 결과와 함께 남긴다

cat <<EOF

준비 끝. 이어서 같은 셸에서 아래 순서로 돌린다.
  export HF_HOME=$HF_HOME
  python finance/gpu/pilot.py --settings 8b_fullkv --limit 2 --max-new 50 --out /tmp/smoke    # 점검: 8B가 GPU에 들어가는지 (몇 분)
  python finance/gpu/pilot.py                                                                # 본 실행: 조합 5개 × 문제 9개
점검에서 메모리 부족(CUDA out of memory)으로 죽으면 GPU가 작은 것이다. 8B는 한 장이 48GB급이어야 한다.
EOF
