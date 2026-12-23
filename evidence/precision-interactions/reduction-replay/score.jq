. as [$dev,$held,$old,$new] |
($dev.samples + $held.samples) as $source |
if length!=4 or ($dev.samples|length)!=384 or ($held.samples|length)!=384 or
   ($dev.checkpoint_sha256!=$held.checkpoint_sha256) or
   ($screen[0].quality_sha!=$dev.panel_sha256 or $screen[0].holdout.quality_sha!=$held.panel_sha256) or
   ([$source[].id]!=[$old[][0]] or [$old[][0]]!=[$new[][0]]) or
   ([$source[].id]|unique|length)!=768 or
   any($new[];length!=3 or (.[1]|type)!="number" or .[1]<0 or .[1]!= (.[1]|floor) or
       (.[2]|type)!="number" or .[2]>0) then error("invalid capture") else . end |
[range(768) as $i | $source[$i] as $q |
 {id:$q.id, holdout:($i>=384), source:($q.answer==$q.token),
  prior:($old[$i][1]==$q.answer), trial:($new[$i][1]==$q.answer),
  changed:($old[$i][1]!=$new[$i][1]), before:($old[$i][1]!=$q.token), after:($new[$i][1]!=$q.token)}] |
group_by(.holdout)[] |
(if .[0].holdout then $screen[0].holdout else $screen[0] end) as $panel |
([$panel.captures[].lost_any[]]|unique) as $missing |
def count(predicate): [.[]|select(predicate)]|length;
{holdout:.[0].holdout, old_correct:count(.prior), correct:count(.trial),
 changed:count(.changed), before:count(.before), after:count(.after),
 lost:[.[]|select(.prior and (.trial|not))|.id],
 gained:[.[]|select(.trial and (.prior|not))|.id],
 lost_source:[.[]|select(.source and (.trial|not))|.id]} |
.required_losses=((($missing-.gained)+.lost)|unique)
