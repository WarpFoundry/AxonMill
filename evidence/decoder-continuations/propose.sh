#!/bin/sh
exec jq -e 'select(.version==1 and .role=="propose")|{version:1,result:[{name:"contiguous",plan:(.request.plan+{contiguous_history:true})}]}'
