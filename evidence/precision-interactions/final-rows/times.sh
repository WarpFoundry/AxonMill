#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
for n in 2 4;do
    gzip -dc "time$n"/{before1,after1,after2,before2}.json.gz |jq -ces --arg n "$n" '
        def med: sort | (.[7]+.[8])/2000000;
        def outputs: map([.token,.score]);
        if length!=4 or any(.[]; map(.length)!=[range(10)|16,128,512]) or
           any(.[][]; (.ns|type!="number" or .<=0) or (.score|type!="number" or isfinite==false or .>0)
                     or (.token|type!="number" or .<0 or floor!=.)) or
           (map(map(.ns))|unique|length)!=4 or
           (.[0]|outputs)!=(.[3]|outputs) or (.[1]|outputs)!=(.[2]|outputs)
        then error("incomplete or unstable measurement") else . end |
        . as [$a,$b,$c,$d] |
        [[$a,$b],[$d,$c]] | map(transpose[6:][]) |
        group_by(.[0].length)[] | {size:$n,rows:.[0][0].length,
          tiled_ms:(map(.[0].ns)|med),serial_ms:(map(.[1].ns)|med),
          delta_ms:(map(.[1].ns-.[0].ns)|med),changed_pairs:map(select(.[0].token!=.[1].token))|length}'
done
