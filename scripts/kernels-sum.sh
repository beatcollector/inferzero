# kernels_sum FOLDER: the sum of a folder of kernel files, as src/kernels_sum.h takes it at the program's start (what it
# is made of is written there); empty where there is none. Sourced by build.sh, which puts it into the programs, and by
# make-package-linux.sh, which checks the package with it.
kernels_sum() {
  local names n
  [ -d "$1" ] && command -v sha256sum >/dev/null || return 0
  names=$(cd "$1" && find . -type f -name '*.cl' | sed 's#^\./##' | LC_ALL=C sort)
  [ -n "$names" ] || return 0
  while IFS= read -r n; do
    printf '%s %s\n' "$n" "$(tr -d '\r' < "$1/$n" | sha256sum | cut -c1-64)"
  done <<< "$names" | sha256sum | cut -c1-16
}
