* needs xtpsvarcsd and xtpqvar on the adopath
version 17
clear all
set more off
mata:
void dm(string scalar f, string scalar m)
{
    real matrix X
    real scalar h, i
    X = st_matrix(m)
    if (rows(X)==0) {
        X = st_numscalar(m)
        if (rows(X)==0) X = .
    }
    if (fileexists(f+".txt")) unlink(f+".txt")
    h = fopen(f+".txt","w")
    for (i=1;i<=rows(X);i++) fput(h, invtokens(strtrim(strofreal(X[i,.],"%24.16g"))))
    fclose(h)
}
end
capture program drop D
program define D
    gettoken f 0 : 0
    foreach m of local 0 {
        local s = subinstr(subinstr("`m'","(","_",.),")","",.)
        mata: dm("`f'_`s'", "`m'")
    }
end
program define usebal
    import delimited using bal.csv, clear asdouble
    xtset id t
end
program define useunb
    import delimited using unb.csv, clear asdouble
    xtset id t
end
