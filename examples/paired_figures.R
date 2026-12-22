# Rscript examples/paired_figures.R examples/paired_results.csv appendix.pdf
args <- commandArgs(TRUE)
d <- read.csv(args[1], stringsAsFactors=FALSE)
cairo_pdf(args[2], width=6.8, height=5.8, family="Arial", pointsize=7)
par(family="Arial", font=2, font.axis=2, font.lab=2, lwd=.55, lend=1,
    xaxs="i", yaxs="i", col="black", col.axis="black", col.lab="black")
page <- function(title, sub) {
  par(mar=rep(0,4))
  plot.new()
  plot.window(c(0,100),c(0,100))
  text(4,95,title,adj=0,cex=1.28)
  text(4,90,sub,adj=0,cex=.96)
}
txt <- function(x,y,label,adj=0,sz=.92) text(x,y,label,adj=adj,cex=sz,font=2)
rule <- function(y) segments(4,y,96,y,lwd=.55)
methods <- c("identity","additive","combat","reference","qc_drift")
compact <- c("Identity","Additive","ComBat","Reference","QC drift")
positions <- c(47,59,71,83,94)
headrow <- function(y) for(j in seq_along(methods)) txt(positions[j],y,compact[j],1)
cells <- function(z,y) {
  for(j in seq_along(methods)) {
    v <- z$estimate[z$method==methods[j] & is.finite(z$estimate)]
    txt(positions[j],y,if(length(v)) sprintf("%.3f",mean(v)) else "\u2014",1)
  }
}
page("Which corrections recover the batch-free measurements?",
     "Paired simulations  |  Mean held-out RMSE in continuous assay units  |  Lower is better")
headrow(82)
rule(79)
scenarios <- c("null","dense","sparse","scale","drift","imbalanced","repeated_visits")
titles <- c("No technical effect","Dense shift","Sparse shift","Scale change","Shift and run-order drift",
            "Dense shift with imbalance","Dense shift with repeat visits")
for(i in seq_along(scenarios)) {
  y <- 78-4.1*i
  txt(4,y,titles[i])
  cells(subset(d,scale=="continuous" & effect==scenarios[i] & metric=="counterfactual_rmse"),y)
}
rule(46)
txt(4,41,"Can the adaptive test detect the simulated shift?",sz=1.13)
txt(4,36,"Rejections at 5% among eligible independent runs, using 99 within-group permutations.")
xs <- c(13,32,51,70,89)
for(i in 1:5) {
  txt(xs[i],29,titles[i],.5)
  z <- subset(d,scale=="continuous" & effect==scenarios[i] & metric=="omnibus_p")
  txt(xs[i],23,paste(sum(z$estimate<=.05),"/",nrow(z)),.5,1.15)
}
txt(4,15,"Each scenario used 20 seeds. Some holdouts lacked both batches within a biological group.")
txt(4,10,"Identity recovers the exact paired null. ComBat had the lowest mean error under scale changes.")
txt(4,5,"Count and methylation scenarios, timing, eligible sample sizes and per-seed estimates are in paired_results.csv.")
page("What changes on real held-out measurements?",
     "Known batches  |  Calibration-only feature selection  |  Lower values indicate closer agreement")
headrow(82)
rule(79)
datasets <- c("quartet-rna","quartet-rna","cellbench","cellbench","serrf","serrf")
endpoints <- c(rep(c("matched_material_batch_rms","material_contrast_rmse"),2),
               "matched_material_batch_rms","validation_within_batch_sd")
labels <- c("Quartet RNA","Donor disagreement","Donor contrast change",
            "CellBench RNA","Mixture disagreement","Mixture contrast change",
            "SERRF lipidomics","Validation disagreement","Within-batch validation SD")
for(i in 1:6) {
  k <- (i-1)%/%2
  y <- 72-19*k-4*((i-1)%%2)
  if(i%%2==1) txt(4,y+4,labels[3*k+1],sz=1.07)
  txt(6,y,labels[3*k+2+(i-1)%%2])
  cells(subset(d,dataset==datasets[i] & metric==endpoints[i]),y)
}
rule(25)
txt(4,21,"Quartet: 40 libraries held out. Additive correction gave the closest agreement across donor replicates.")
txt(4,16,"CellBench: matched mixture and RNA input mass. Reference-based correction lacked a common QC.")
txt(4,11,"SERRF: 12 validation injections. QC drift gave the smallest within-batch SD; additive gave the smallest")
txt(4,7,"between-batch disagreement. Within-batch additive offsets preserve material contrasts by construction.")
txt(4,3,"Units: Quartet log2 expression, CellBench log2 CPM, SERRF log2 intensity. Dashes mark ineligible methods.")
page("Does correction improve recovery across assay scales?",
     "Paired difference in held-out RMSE from identity  |  Mean and 95% t interval across 20 seeds")
txt(4,83,"Dense technical shifts",sz=1.1)
txt(52,83,"Scale changes",sz=1.1)
assays <- c("continuous","counts","methylated")
for(k in seq_along(assays)) for(i in 1:2) {
  left <- 4+48*(i-1)
  top <- 74-21*(k-1)
  z <- subset(d,scale==assays[k] & effect==c("dense","scale")[i] & metric=="counterfactual_rmse")
  a <- subset(z,method=="identity")
  results <- lapply(methods[-1], function(m) {
    v <- merge(a,subset(z,method==m),by="seed")
    diff <- v$estimate.y-v$estimate.x
    c(mean(diff),qt(.975,length(diff)-1)*sd(diff)/sqrt(length(diff)))
  })
  bounds <- range(0,unlist(lapply(results,function(v) v[1]+c(-1,1)*v[2])))
  axisx <- function(v) left+13+27*(v-bounds[1])/diff(bounds)
  txt(left,top+3,c("Continuous","Count / log2 CPM","Methylation / log2 odds")[k])
  segments(axisx(0),top-13,axisx(0),top,col="#8a8985",lwd=.55)
  for(j in 1:4) {
    y <- top-2.8*j
    v <- results[[j]]
    txt(left,y,compact[j+1],sz=.86)
    segments(axisx(v[1]-v[2]),y,axisx(v[1]+v[2]),y,lwd=.55)
    points(axisx(v[1]),y,pch=16,cex=.49)
  }
  segments(axisx(bounds[1]),top-13,axisx(bounds[2]),top-13,lwd=.55)
  txt(axisx(bounds[1]),top-15,sprintf("%.2f",bounds[1]),0,.85)
  txt(axisx(bounds[2]),top-15,sprintf("%.2f",bounds[2]),1,.85)
}
txt(4,10,"Values below zero indicate lower error than identity. Each panel uses its own labeled range.")
txt(4,5,"Intervals describe variation over independent simulated datasets under the specified generator.")
dev.off()

