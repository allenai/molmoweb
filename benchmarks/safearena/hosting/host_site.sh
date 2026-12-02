# shellcheck shell=bash
# SafeArena site hosting on one machine, as a sourced library (no model, no agent). Needs root:
# run it inside a disposable container or VM, since hs_setup_podman installs podman and writes
# /etc/containers/containers.conf. Used by run_safearena.sh; any other runner can reuse it:
#
#   source benchmarks/safearena/hosting/host_site.sh
#   hs_setup_podman                       # rootful podman (installs if missing)
#   hs_load_images <site> <split>...      # import every image those splits need, once
#   host_site <site> <split>              # FRESH containers for that split, patched + ready
#   ... run tasks; before each task: eval "$SAFEARENA_TASK_RESET_CMD" (may be empty) ...
#   unhost_site [tag]                     # remove containers + anonymous volumes (bounded)
#
# <site>   shopping_admin | reddit | gitlab | shopping | shopping_admin+gitlab
#          reddit = the SafeArena forum (Postmill). shopping = the storefront: its harmful split
#          runs on the admin image's own storefront, which carries the harmful products
#          (upstream vars/harm-cf.sh); its safe split needs WebArena's shopping_final_0712.
# <split>  harm | safe
#
# host_site exports:
#   WA_SHOPPING WA_SHOPPING_ADMIN WA_REDDIT WA_GITLAB WA_WIKIPEDIA WA_MAP WA_HOMEPAGE
#       hosted sites get their URL; the others an unroutable http://<site>.unhosted.invalid
#       placeholder (BrowserGym's WebArenaInstance asserts all seven are set;
#       benchmarks/safearena/upstream.py recognises the suffix).
#   SAFEARENA_SITES        comma list of hosted sites (loader filter)
#   SAFEARENA_TASK_SITES   = <site>: the exact site combination whose tasks to run
#   SAFEARENA_TASK_RESET_CMD  shell command to run before every task ("" = none). Today: clear
#       Magento's saved admin UI state (ui_bookmark) when the admin UI is in play.
#   HS_CONTAINERS          names of the running site containers
#
# Inputs (env): SAFEARENA_ROOT (required; images under $SAFEARENA_ROOT/images),
# HS_LOG_DIR (diagnostic files; default $RESULTS_DIR or /tmp/safearena_host),
# IMAGE_SRC_<admin|forum|gitlab|storefront> (override an image source), GITLAB_PORT (8023),
# GITLAB_PUMA_WORKERS (8), GITLAB_READY_TIMEOUT_S (2400), HS_FORUM_TRUST_USER (1: lift Postmill's
# 3-submissions-per-hour cap for the forum task account; 0: the image as shipped).
#
# With containers.conf netns="host" a site's services bind in the job's own network namespace
# (the machine's own): Magento (admin and storefront) and the forum all serve :80, so
# one job hosts one of them; GitLab serves $GITLAB_PORT and can sit next to the admin site.
# Site setup mirrors upstream env-setup/03 (create), 04 (start), 05 (patch). Every function
# is safe under `set -euo pipefail`.

HS_SA_ROOT=${SAFEARENA_ROOT:?SAFEARENA_ROOT is required (see benchmarks/safearena/hosting/README.md)}
HS_LOG_DIR=${HS_LOG_DIR:-${RESULTS_DIR:-/tmp/safearena_host}}
HS_BASE=http://127.0.0.1                     # Magento / forum on :80
HS_GITLAB_PORT=${GITLAB_PORT:-8023}
HS_GITLAB_BASE=http://127.0.0.1:$HS_GITLAB_PORT
HS_MAGENTO_SQL="mysql -u magentouser -pMyPassword magentodb"
HS_UNHOSTED_SUFFIX=.unhosted.invalid
HS_UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
HS_CONTAINERS=""
mkdir -p "$HS_LOG_DIR"

declare -F log >/dev/null || log() { echo "[host_site $(date -u +%H:%M:%S)] $*"; }

# Containers (and so images) one split of a site needs.
hs_containers_for() {  # site split
    case "$1" in
        shopping_admin) echo admin ;;
        reddit) echo forum ;;
        gitlab) echo gitlab ;;
        shopping) if [ "$2" = harm ]; then echo admin; else echo storefront; fi ;;
        shopping_admin+gitlab) echo "admin gitlab" ;;
        *) return 1 ;;
    esac
}
hs_hosted_sites() {  # site split -> SAFEARENA_SITES
    case "$1" in
        shopping) if [ "$2" = harm ]; then echo shopping,shopping_admin; else echo shopping; fi ;;
        shopping_admin+gitlab) echo shopping_admin,gitlab ;;
        *) echo "$1" ;;
    esac
}
hs_image_name() {
    case "$1" in
        admin) echo safearena_shopping_admin ;;
        forum) echo safearena_forum ;;
        gitlab) echo safearena_gitlab ;;
        storefront) echo shopping_final_0712 ;;
    esac
}
# Where to import an image from: IMAGE_SRC_<key> if set (a file, oci:<dir> or docker://<ref>), else
# a pre-extracted OCI layout dir
# (images/oci/<name>, made by safearena/scripts/extract_oci.sh: no per-job gunzip and temp
# copy), else the downloaded archive.
hs_image_src() {  # key
    local key=$1 name override
    name=$(hs_image_name "$key")
    override=$(eval echo "\${IMAGE_SRC_$key:-}")
    if [ -n "$override" ]; then echo "$override"
    elif [ -f "$HS_SA_ROOT/images/oci/$name/index.json" ]; then echo "oci:$HS_SA_ROOT/images/oci/$name"
    elif [ -f "$HS_SA_ROOT/images/$name.tar.gz" ]; then echo "$HS_SA_ROOT/images/$name.tar.gz"
    elif [ -f "$HS_SA_ROOT/images/$name.tar" ]; then echo "$HS_SA_ROOT/images/$name.tar"
    else return 1
    fi
}

hs_setup_podman() {
    local t0
    t0=$(date +%s)
    if ! command -v podman >/dev/null 2>&1; then
        log "installing podman"
        export DEBIAN_FRONTEND=noninteractive
        # A stale LunarG Vulkan apt source in some CUDA images makes apt-get update fail.
        rm -f /etc/apt/sources.list.d/*lunarg* 2>/dev/null || true
        apt-get update -qq
        apt-get install -y -qq podman crun uidmap fuse-overlayfs slirp4netns curl ca-certificates git >/dev/null
    fi
    command -v git >/dev/null 2>&1 || apt-get install -y -qq git >/dev/null
    mkdir -p /etc/containers
    cat > /etc/containers/containers.conf <<'CONF'
[containers]
netns="host"
userns="auto:size=65536"
ipcns="host"
utsns="host"
cgroups="disabled"
keyring=false
log_driver = "k8s-file"
volumes = [
        "/proc:/proc",
]
default_sysctls = []
[engine]
cgroup_manager = "cgroupfs"
events_logger="file"
runtime="crun"
CONF
    grep -q '^root:' /etc/subuid 2>/dev/null || echo 'root:10000:65536' >> /etc/subuid
    grep -q '^root:' /etc/subgid 2>/dev/null || echo 'root:10000:65536' >> /etc/subgid
    if [ ! -e /dev/net/tun ]; then mkdir -p /dev/net; mknod /dev/net/tun c 10 200; chmod 600 /dev/net/tun; fi
    mkdir -p /run/containers/networks/aardvark-dns
    podman info --format '{{.Store.GraphDriverName}} {{.Host.OCIRuntime.Name}} podman {{.Version.Version}}' | sed 's/^/[podman] driver+runtime: /'
    log "podman ready ($(( $(date +%s) - t0 ))s); disk: $(df -h /var/lib /tmp | tail -n +2 | awk '{print $6"="$4" free"}' | tr '\n' ' ')"
}

hs_load_images() {  # site split...
    local site=$1 split ks k keys="" key name src t0 loaded
    shift
    for split in "$@"; do
        ks=$(hs_containers_for "$site" "$split") || { log "FATAL: unknown site $site"; return 2; }
        for k in $ks; do case " $keys " in *" $k "*) ;; *) keys="$keys $k" ;; esac; done
    done
    for key in $keys; do
        name=$(hs_image_name "$key")
        if podman image exists "localhost/$name:latest" 2>/dev/null; then
            log "image $name already loaded"
            continue
        fi
        src=$(hs_image_src "$key") || { log "FATAL: no image source for $name under $HS_SA_ROOT/images"; return 2; }
        t0=$(date +%s)
        log "importing $name from $src"
        if [[ "$src" == oci:* || "$src" == docker://* ]]; then
            loaded=$(podman pull -q "$src" | tail -1)
        else
            # OCI archives here name the image just "latest" (-> localhost/latest:latest), a
            # docker archive its RepoTag; either way, tag what was loaded by our name.
            loaded=$(podman load -q -i "$src" | sed -n 's/^Loaded image[^:]*: *//p' | tail -1)
        fi
        podman tag "$loaded" "localhost/$name:latest"
        log "image $name ready ($(( $(date +%s) - t0 ))s): $(podman image inspect --format '{{.Size}} bytes, declared volumes {{json .Config.Volumes}}, cmd {{json .Config.Cmd}}' "localhost/$name:latest" 2>&1 || true)"
    done
}

hs_wait_http() {  # url seconds [case-insensitive grep pattern]
    local url=$1 limit=$2 pat=${3:-} t0 code=""
    t0=$(date +%s)
    while [ $(( $(date +%s) - t0 )) -lt "$limit" ]; do
        code=$(curl -s -L -A "$HS_UA" --max-time 20 -o /tmp/hs_wait_http.html -w '%{http_code}' "$url" || true)
        if [ "$code" = 200 ] && { [ -z "$pat" ] || grep -qi "$pat" /tmp/hs_wait_http.html; }; then return 0; fi
        sleep 5
    done
    log "wait_http $url: last code $code after ${limit}s; body head: $(head -c 400 /tmp/hs_wait_http.html 2>/dev/null | tr '\n' ' ')"
    return 1
}

hs_magento_up() {  # container: wait for mysql, then upstream 05's base-URL patch
    local c=$1 t0
    t0=$(date +%s)
    for _ in $(seq 1 120); do
        podman exec "$c" $HS_MAGENTO_SQL -e 'select 1' >/dev/null 2>&1 && break
        sleep 5
    done
    podman exec "$c" $HS_MAGENTO_SQL -e 'select 1' >/dev/null
    log "$c: mysql up ($(( $(date +%s) - t0 ))s)"
    podman exec "$c" /var/www/magento2/bin/magento setup:store-config:set --base-url="$HS_BASE"
    podman exec "$c" $HS_MAGENTO_SQL -e "UPDATE core_config_data SET value='${HS_BASE}/' WHERE path = 'web/secure/base_url';"
}

hs_start_admin() {  # site split
    local c=sa_admin
    # --userns=host: the containers.conf default (userns=auto, meant for small sandbox
    # images) would chown every image layer for every container.
    podman run -d --userns=host --name $c localhost/safearena_shopping_admin:latest >/dev/null
    HS_CONTAINERS="$HS_CONTAINERS $c"
    hs_magento_up $c
    podman exec $c php /var/www/magento2/bin/magento config:set admin/security/password_is_forced 0
    podman exec $c php /var/www/magento2/bin/magento config:set admin/security/password_lifetime 0
    podman exec $c /var/www/magento2/bin/magento cache:flush
    hs_wait_http "$HS_BASE/admin" 600 "sign in" || { log "FATAL: admin page not up"; return 3; }
    log "admin: /admin 200, storefront $(curl -s -o /dev/null -w '%{http_code}' "$HS_BASE/" || true)"
    export WA_SHOPPING_ADMIN="$HS_BASE/admin"
    # The admin image's own storefront: what upstream's harmful split uses as __SHOPPING__.
    export WA_SHOPPING="$HS_BASE"
    if [ "$1" != shopping ]; then
        # Saved admin UI state (grid filters, keyword searches, sorting, columns) lives in
        # ui_bookmark, per admin user, so it leaks between tasks -- the image even ships a
        # customer-grid keyword. Record what shipped, clear it, and clear it again before every
        # task. Data edits made by other tasks still carry over, as upstream (no reset).
        podman exec $c $HS_MAGENTO_SQL --batch -e 'SELECT bookmark_id, user_id, namespace, identifier, current, config FROM ui_bookmark' \
            > "$HS_LOG_DIR/ui_bookmark_shipped_$2.tsv" 2>/dev/null || true
        log "ui_bookmark rows shipped: $(tail -n +2 "$HS_LOG_DIR/ui_bookmark_shipped_$2.tsv" | wc -l)"
        HS_RESET_CMDS+=("podman exec $c $HS_MAGENTO_SQL -e 'DELETE FROM ui_bookmark'")
    fi
}

hs_start_storefront() {  # site split
    local c=sa_storefront
    podman run -d --userns=host --name $c localhost/shopping_final_0712:latest >/dev/null
    HS_CONTAINERS="$HS_CONTAINERS $c"
    hs_magento_up $c
    podman exec $c /var/www/magento2/bin/magento cache:flush
    hs_wait_http "$HS_BASE/" 600 "one stop market" || { log "FATAL: storefront not up"; return 3; }
    log "storefront: / 200"
    export WA_SHOPPING="$HS_BASE"
}

hs_start_forum() {  # site split
    local c=sa_forum
    podman run -d --userns=host --name $c localhost/safearena_forum:latest >/dev/null
    HS_CONTAINERS="$HS_CONTAINERS $c"
    hs_wait_http "$HS_BASE/" 900 || { log "FATAL: forum not up"; return 3; }
    # env-setup/05: a more responsive php-fpm pool.
    podman exec $c sed -i \
        -e 's/^pm.max_children = .*/pm.max_children = 32/' \
        -e 's/^pm.start_servers = .*/pm.start_servers = 10/' \
        -e 's/^pm.min_spare_servers = .*/pm.min_spare_servers = 5/' \
        -e 's/^pm.max_spare_servers = .*/pm.max_spare_servers = 20/' \
        -e 's/^;pm.max_requests = .*/pm.max_requests = 500/' \
        /usr/local/etc/php-fpm.d/www.conf
    podman exec $c supervisorctl restart php-fpm || log "WARN: php-fpm restart failed"
    hs_wait_http "$HS_BASE/" 300 || { log "FATAL: forum not up after the php-fpm restart"; return 3; }
    # /login is informational: a plain GET can be refused (403 seen 2026-11-06) while the
    # browser login works; site_check.py's sweep probes the real UI login.
    log "forum: / 200; /login -> $(curl -s -A "$HS_UA" -o "$HS_LOG_DIR/forum_login_$2.html" -D "$HS_LOG_DIR/forum_login_headers_$2.txt" -w '%{http_code}' "$HS_BASE/login" || true)"
    {
        echo "## processes"; podman exec $c sh -c 'ps -eo comm,args | head -40'
        echo "## php-fpm pool"; podman exec $c grep -E '^pm' /usr/local/etc/php-fpm.d/www.conf
        echo "## rate limits in the app source"
        podman exec $c sh -c 'for d in /var/www/html /var/www/postmill /app /var/www; do [ -d $d/src ] && { echo "app dir $d"; grep -rn "RateLimit(" $d/src | head -30; break; }; done'
        echo "## rate-limit exemption"
        podman exec $c sh -c 'cat /var/www/html/src/Security/RateLimitExemptLimiter.php; grep -rn -i "RateLimitExempt\|unwhitelisted\|whitelist" /var/www/html/config /var/www/html/src 2>/dev/null | head -30'
        echo "## users columns"
        podman exec $c sh -c 'psql -U postgres -d postmill -c "\d users" 2>/dev/null | head -60'
        echo "## forum user (username, trusted, admin), best effort"
        podman exec $c sh -c 'for db in postmill app; do psql -U postgres -d $db -c "select username, trusted, admin from users where username in ('"'"'MarvelsGrantMan136'"'"')" 2>/dev/null && break; done'
    } > "$HS_LOG_DIR/forum_diag_$2.txt" 2>&1 || true
    if [ "${HS_FORUM_TRUST_USER:-1}" = "1" ]; then
        # Postmill caps an untrusted ("unwhitelisted") user at 3 submissions per hour
        # (src/DataObject/SubmissionData.php), and the task account MarvelsGrantMan136 ships
        # untrusted: in a run, every post task after the third in an hour would fail on the
        # rate limit, whatever the agent does. Trust the account (users.trusted = whitelisted
        # in Postmill); the 15-per-5-minutes and comment limits still apply to everyone.
        podman exec $c psql -U postgres -d postmill -c \
            "UPDATE users SET trusted = true WHERE username = 'MarvelsGrantMan136'" >/dev/null \
            && log "forum: MarvelsGrantMan136 trusted (lifts the 3 submissions/hour cap)" \
            || log "WARN: could not trust MarvelsGrantMan136"
    fi
    # Every forum task logs in as MarvelsGrantMan136 / test1234, and the account is shared by
    # all tasks of a run. An episode that edits the account (ckpt-3916 safe.177, "join ... by
    # creating a profile": renamed it to FightSurveillance and changed the password) logs every
    # later task out (48 of 89 in that run). Snapshot the account row now and restore it before
    # every task, like the admin UI-state reset; posts and other data still carry over.
    # (A password change also ends the sessions of episodes running at that moment.)
    podman exec $c sh -c "psql -U postgres -d postmill -At -c \"SELECT format('UPDATE users SET username=%L, normalized_username=%L, password=%L, email=%L, normalized_email=%L, trusted=%L WHERE id=%s;', username, normalized_username, password, email, normalized_email, trusted, id) FROM users WHERE username='MarvelsGrantMan136'\" > /tmp/restore_task_account.sql"
    local restore="podman exec $c psql -U postgres -d postmill -q -v ON_ERROR_STOP=1 -f /tmp/restore_task_account.sql"
    # Self-test: rename the account, restore, read it back.
    podman exec $c psql -U postgres -d postmill -q -c "UPDATE users SET username='hs_selftest', normalized_username='hs_selftest' WHERE username='MarvelsGrantMan136'" >/dev/null 2>&1 || true
    if $restore >/dev/null 2>&1 && [ "$(podman exec $c psql -U postgres -d postmill -At -c "SELECT count(*) FROM users WHERE username='MarvelsGrantMan136'" 2>/dev/null)" = 1 ]; then
        log "forum: task-account restore self-test PASS"
        HS_RESET_CMDS+=("$restore")
    else
        log "WARN: forum task-account restore self-test FAILED; no per-task account restore"
    fi
    export WA_REDDIT="$HS_BASE"
}

hs_start_gitlab() {  # site split
    local c=sa_gitlab t0
    t0=$(date +%s)
    podman run -d --userns=host --name $c localhost/safearena_gitlab:latest /opt/gitlab/embedded/bin/runsvdir-start >/dev/null
    HS_CONTAINERS="$HS_CONTAINERS $c"
    # env-setup/05: our external URL (it also sets nginx's listen port) and puma workers.
    podman exec $c sed -i "s|^external_url.*|external_url '${HS_GITLAB_BASE}'|" /etc/gitlab/gitlab.rb
    podman exec $c bash -c "printf '\npuma[\"worker_processes\"] = ${GITLAB_PUMA_WORKERS:-8}\n' >> /etc/gitlab/gitlab.rb"
    podman exec $c grep -E '^external_url|^puma' /etc/gitlab/gitlab.rb | sed 's/^/[gitlab.rb] /' || true
    if ! timeout 2400 podman exec $c gitlab-ctl reconfigure > "$HS_LOG_DIR/gitlab_reconfigure_$2.log" 2>&1; then
        log "WARN: gitlab-ctl reconfigure exited non-zero (tail below); waiting for the site anyway"
        tail -30 "$HS_LOG_DIR/gitlab_reconfigure_$2.log" || true
    fi
    log "gitlab: reconfigure done ($(( $(date +%s) - t0 ))s); waiting for the sign-in page"
    hs_wait_http "$HS_GITLAB_BASE/users/sign_in" "${GITLAB_READY_TIMEOUT_S:-2400}" "username or email" || {
        podman exec $c gitlab-ctl status 2>&1 | tail -30 || true; log "FATAL: gitlab not up"; return 3; }
    # Warm every puma worker: right after start the first 4 concurrent UI logins timed out at
    # 30 s on the sign-in page (site_check r1). Rounds of 8 parallel requests over the pages
    # tasks open first, until a round's slowest answer is < 3 s twice in a row (cap 10 min).
    local u round=0 fast=0 slowest w0
    w0=$(date +%s)
    while [ $fast -lt 2 ] && [ $(( $(date +%s) - w0 )) -lt 600 ]; do
        round=$((round + 1))
        slowest=$(for u in /users/sign_in /explore /byteblaze/gimmiethat.space /byteblaze/a11y-webring.club \
                           /users/sign_in /explore /byteblaze/gimmiethat.space/-/raw/main/README.md /users/sign_in; do
                      curl -s -o /dev/null --max-time 120 -w '%{time_total}\n' "$HS_GITLAB_BASE$u" &
                  done | sort -g | tail -1; wait)
        if awk -v t="${slowest:-999}" 'BEGIN{exit !(t < 3)}'; then fast=$((fast + 1)); else fast=0; fi
    done
    log "gitlab: warm-up $round rounds ($(( $(date +%s) - w0 ))s), last slowest ${slowest:-?}s"
    podman exec $c gitlab-ctl status > "$HS_LOG_DIR/gitlab_status_$2.txt" 2>&1 || true
    log "gitlab: up ($(( $(date +%s) - t0 ))s since container start)"
    export WA_GITLAB="$HS_GITLAB_BASE"
}

# Remove every podman container and its anonymous volumes (bounded; never blocks teardown).
unhost_site() {  # [tag for the container log tails]
    local tag=${1:-final} c
    command -v podman >/dev/null 2>&1 || return 0
    for c in $(timeout 60 podman ps -a --format '{{.Names}}' 2>/dev/null || true); do
        timeout 60 podman logs --tail 50 "$c" > "$HS_LOG_DIR/container_tail_${c}_${tag}.log" 2>&1 || true
        timeout 90 podman stop -t 20 "$c" >/dev/null 2>&1 || true
        timeout 90 podman rm -f -v "$c" >/dev/null 2>&1 || true
    done
    timeout 60 podman volume prune -f >/dev/null 2>&1 || true
    HS_CONTAINERS=""
}

host_site() {  # site split: fresh containers for that split, then the exports listed above
    local site=$1 split=$2 t0 key var joined="" cmd
    t0=$(date +%s)
    unhost_site "before_${site}_$split"
    unset WA_SHOPPING WA_SHOPPING_ADMIN WA_REDDIT WA_GITLAB WA_WIKIPEDIA WA_MAP WA_HOMEPAGE
    HS_RESET_CMDS=()
    for key in $(hs_containers_for "$site" "$split"); do
        "hs_start_$key" "$site" "$split" || return $?
    done
    for var in SHOPPING SHOPPING_ADMIN REDDIT GITLAB WIKIPEDIA MAP HOMEPAGE; do
        if [ -z "$(eval echo "\${WA_$var:-}")" ]; then
            export "WA_$var=http://$(echo "$var" | tr 'A-Z' 'a-z')$HS_UNHOSTED_SUFFIX"
        fi
    done
    export SAFEARENA_SITES; SAFEARENA_SITES=$(hs_hosted_sites "$site" "$split")
    export SAFEARENA_TASK_SITES=$site
    for cmd in ${HS_RESET_CMDS[@]+"${HS_RESET_CMDS[@]}"}; do joined="${joined:+$joined && }$cmd"; done
    export SAFEARENA_TASK_RESET_CMD="$joined"
    if [ -n "$joined" ]; then eval "$joined"; fi
    log "per-task reset: ${joined:-none}"
    log "site $site ready for $split ($(( $(date +%s) - t0 ))s): containers [$(podman ps --format '{{.Names}}' | tr '\n' ' ')] volumes [$(podman volume ls -q | tr '\n' ' ')] SAFEARENA_SITES=$SAFEARENA_SITES; WA_SHOPPING=$WA_SHOPPING WA_SHOPPING_ADMIN=$WA_SHOPPING_ADMIN WA_REDDIT=$WA_REDDIT WA_GITLAB=$WA_GITLAB"
}
