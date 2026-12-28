#!/bin/bash
# Batch driver: sweep 'CERN Published Articles' year by year into
# /global/homes/a/asopio/atlas/datasets/cds/cpa/<year>/.
#
# Resumable: re-running a year skips PDFs already on disk.
# Logs:      ${outputDir}/logs/cdsdl_${catShort}_<year>.out  (stdout+stderr)
#
# NOTE (pre-1990): CDS's creation-date index does not reach before
# 1990-01-01.  --dateRange for a range that ends before 1990 is REFUSED by
# export_cds_pdfs.py (exit 4) instead of silently downloading the whole
# collection.  Pre-1990 years are therefore swept with a PUBLICATION-year
# filter (--query 'year:YYYY'), which the server does honour; 1990+ years
# use --dateRange (record creation date).
#
# NOTE (restricted collections): to sweep an ATLAS-internal collection (e.g.
# 'ATLAS Communications Physics'), set cookieFile below to a Netscape cookie
# dump of a valid CERN SSO session (see download/cds_login_helper.py). CERN
# SSO sessions expire after a few hours; a failed year with exit 5 means the
# session lapsed -- re-export the cookie and re-run (already-downloaded PDFs
# are kept).

set -uo pipefail

ymin=1988
ymax=1990

catName="CERN Published Articles"
catShort=cpa

# Empty for public collections; set to a cookie file for restricted ones, e.g.
#   cookieFile=/global/homes/a/asopio/atlas/datasets/cds/cds_cookies.txt
cookieFile=""

outputDirPrefix=/global/homes/a/asopio/atlas/datasets/cds
outputDir=${outputDirPrefix}/${catShort}

mkdir -p ${outputDir}/logs

failed=()

for year in $(seq $ymin $ymax); do
#    for month in {01..12}; do
#        # Determine the last day of the month (leap-year aware)
#        mdfinal=$(date -d "${year}-${month}-01 +1 month -1 day" +%d)
#        echo "Downloading category ${catShort}=${catName} entries from ${year}/${month}"
#        echo "Saving pdfs to ${outputDir}/${year}-${month}"
#        pixi run python export_cds_pdfs.py  \
#             "${catName}" \
#             --outputDir ${outputDir}/${year}-${month} \
#             --dateRange ${year}-${month}-01--${year}-${month}-${mdfinal} \
#             --maxRecords 100000 --debug 2>&1 | tee ${outputDir}/logs/cdsdl_${catShort}_${year}-${month}.out
#        status=${PIPESTATUS[0]}
#        echo "Done. $(find ${outputDir}/${year}-${month} -name '*.pdf' | wc -l) pdf files in ${outputDir}/${year}-${month} (exit ${status})"
#    done

    if [ $year -lt 1990 ]; then
        # publication-year filter: the creation-date index starts in 1990
        filterArgs="--query year:${year}"
    else
        filterArgs="--dateRange ${year}-01-01--${year}-12-31"
    fi
    echo "Downloading category ${catShort}=${catName} entries from ${year}"
    echo "Saving pdfs to ${outputDir}/${year}"

    # shellcheck disable=SC2086
    pixi run python export_cds_pdfs.py  \
         "${catName}" \
         --outputDir ${outputDir}/${year} \
         ${filterArgs} \
         ${cookieFile:+--cookieFile ${cookieFile}} \
         --maxRecords 100000 --debug 2>&1 | tee ${outputDir}/logs/cdsdl_${catShort}_${year}.out
    status=${PIPESTATUS[0]}

    if [ ${status} -eq 5 ]; then
        echo "** ${year}: CERN SSO session missing/expired (exit 5) -- re-export the cookie and re-run"
        break
    fi

    if [ $status -ne 0 ]; then
        echo "** ${year}: FAILED (exit ${status}) -- see ${outputDir}/logs/cdsdl_${catShort}_${year}.out"
        failed+=("${year}")
        continue
    fi

    echo "Done. $(find ${outputDir}/${year} -name '*.pdf' | wc -l) pdf files in ${outputDir}/${year}"
done

echo
if [ ${#failed[@]} -gt 0 ]; then
    echo "SUMMARY: failed years: ${failed[*]}"
    exit 1
fi
echo "SUMMARY: all years done."
